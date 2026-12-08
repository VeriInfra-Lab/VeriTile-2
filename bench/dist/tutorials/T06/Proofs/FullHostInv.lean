import bench.dist.tutorials.T06.Proofs.FullHost

/-! Reachability invariant `Inv`, fault-freedom (`full_no_fault`), and universal
postcondition (`full_post`) for the single-scheduler full T06 launch
`FullHost.launch`. -/

namespace VeriTile.Bench.T06.FullHost
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open VeriTile.Bench.T06.WorldBarrier
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private wordFrom from bench.dist.tutorials.T06.Proofs.FinalFour

/-! ## 1. Helper predicates, address lemmas, and `EmKind` classification -/

def isMarkerRegion (reg : RegionName) : Bool :=
  reg.name == "T06.k11.start" || reg.name == "T06.k11.done" ||
  reg.name == "T06.k12.start" || reg.name == "T06.k12.issued" ||
  reg.name == "T06.red.done" || reg.name == "T06.final.stream"

def k11DoneCount (s : Config Nat) (r : Fin 4) (e : Fin 2) : Nat :=
  (List.finRange 128).countP fun t =>
    decide ((if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r e t))

def delCount (tma : Bool) (w : CellWrites) (s : Config Nat) (r : Fin 4) : Nat :=
  Counter.value (launch tma w).initialCount s.trace (.delivered (WorldBarrier.issuer r))

def initCount (s : Config Nat) (r : Fin 4) : Nat :=
  s.trace.countP fun x => decide (x.2 = .initiate (transfer r))

def k11SendRole (n dst src : Fin 2) (e : Fin 2) : Role :=
  .k11 (rankAt n src) e ⟨dst.val, by omega⟩

def k11RecvRole (n dst src : Fin 2) (e : Fin 2) : Role :=
  .k11 (rankAt n dst) e ⟨src.val, by omega⟩

def k11SendSetEm (n dst src : Fin 2) (e : Fin 2) : Emission :=
  ⟨k11Lane (rankAt n src) e ⟨dst.val, by omega⟩,
   .bump ⟨.word (NativeWorld.flag n dst src), .set, 1, .atomic .sys .release⟩, .noValue⟩

def k11RecvWaitEm (n dst src : Fin 2) (e : Fin 2) : Emission :=
  ⟨k11Lane (rankAt n dst) e ⟨src.val, by omega⟩,
   .wait (.word (NativeWorld.flag n dst src)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def k11RecvSetEm (n dst src : Fin 2) (e : Fin 2) : Emission :=
  ⟨k11Lane (rankAt n dst) e ⟨src.val, by omega⟩,
   .bump ⟨.word (NativeWorld.flag n dst src), .set, 0, .atomic .sys .relaxed⟩, .noValue⟩

def segReads : Role → Nat → Set Addr
  | .main r, 0 => scatterReads r 0
  | .main r, 2 => scatterReads r 1
  | .reduce r, 1 => localReduceReads r 0
  | .reduce r, 4 => localReduceReads r 1
  | .reduce r, 5 => localCopyReads r
  | .issuer r, 4 => FinalFour.reads r
  | _, _ => ∅

def segWrites : Role → Nat → Set Addr
  | .main r, 0 => scatterWrites r 0
  | .main r, 2 => scatterWrites r 1
  | .reduce r, 1 => localReduceWrites r 0
  | .reduce r, 4 => localReduceWrites r 1
  | .reduce r, 5 => localCopyWrites r
  | .issuer r, 4 => FinalFour.writes r
  | _, _ => ∅

theorem roleSeg_reads (tma : Bool) (rl : Role) (pc : Nat) (m : DistState) :
    (roleSeg tma rl pc).reads m = segReads rl pc := by
  cases rl <;> rcases pc with _ | _ | _ | _ | _ | _ | _ <;> rfl

theorem roleSeg_writes (tma : Bool) (rl : Role) (pc : Nat) (m : DistState) :
    (roleSeg tma rl pc).writes m = segWrites rl pc := by
  cases rl <;> rcases pc with _ | _ | _ | _ | _ | _ | _ <;> rfl

theorem rankAt_node_local (r : Fin 4) : rankAt (node r) (localRank r) = r := by fin_cases r <;> rfl
theorem node_rankAt (n l : Fin 2) : node (rankAt n l) = n := by fin_cases n <;> fin_cases l <;> rfl
theorem localRank_rankAt (n l : Fin 2) : localRank (rankAt n l) = l := by fin_cases n <;> fin_cases l <;> rfl
theorem peer_peer (r : Fin 4) : peer (peer r) = r := by fin_cases r <;> rfl
theorem srcOf_eq_partial (r : Fin 4) : srcOf r = partialSlot r (target r 0) := by fin_cases r <;> rfl
theorem partial1_eq_node (r : Fin 4) : partialSlot r (target r 1) = partialSlot r (node r) := by fin_cases r <;> rfl
theorem transfer_src (r : Fin 4) : (transfer r).src = [srcOf r] := by fin_cases r <;> rfl
theorem transfer_dst (r : Fin 4) : (transfer r).dst = [dstOf r] := by fin_cases r <;> rfl
theorem transfer_nbi (r : Fin 4) : (transfer r).nbi = Bool.false := by fin_cases r <;> rfl
theorem transfer_completion (r : Fin 4) :
    (transfer r).completion = some ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
  fin_cases r <;> rfl
theorem dstOf_inj {r q : Fin 4} (h : dstOf r = dstOf q) : r = q := by
  fin_cases r <;> fin_cases q <;> first | rfl | exact absurd h (by decide)
theorem transfer_inj {r q : Fin 4} (h : transfer r = transfer q) : r = q := by
  have hd := congrArg Transfer.dst h
  rw [transfer_dst, transfer_dst] at hd
  exact dstOf_inj (List.cons.inj hd).1
theorem dstOf_ne_ownSlot (r q : Fin 4) : dstOf r ≠ ownSlot q := by fin_cases r <;> fin_cases q <;> decide
theorem finalSlot_cases (r : Fin 4) (k : Fin 2) :
    (k = node r ∧ FinalFour.slot r k = ownSlot r) ∨
    (k ≠ node r ∧ FinalFour.slot r k = dstOf (peer r)) := by
  fin_cases r <;> fin_cases k <;> decide

theorem k11Send_snd_head (n dst src : Fin 2) (e : Fin 2) :
    (k11Send (rankAt n src) e dst).2 = [k11SendSetEm n dst src e] := by
  simp [k11Send, k11SendSetEm, node_rankAt, localRank_rankAt]

theorem k11Recv_fst (n dst src : Fin 2) (e : Fin 2) :
    (k11Recv (rankAt n dst) e src).1 = k11RecvWaitEm n dst src e := by
  simp [k11Recv, k11RecvWaitEm, node_rankAt, localRank_rankAt]

theorem k11Recv_snd_head (n dst src : Fin 2) (e : Fin 2) :
    (k11Recv (rankAt n dst) e src).2 = [k11RecvSetEm n dst src e] := by
  simp [k11Recv, k11RecvSetEm, node_rankAt, localRank_rankAt]

theorem countP_finRange_eq_all {N : Nat} {p : Fin N → Bool}
    (h : N ≤ (List.finRange N).countP p) (t : Fin N) : p t = Bool.true := by
  have go : ∀ (l : List (Fin N)), l.length ≤ l.countP p → ∀ x ∈ l, p x = Bool.true := by
    intro l hl x hx
    induction l with
    | nil => cases hx
    | cons a as ih =>
      simp only [List.length_cons, List.countP_cons] at hl
      have hle := List.countP_le_length (l := as) (p := p)
      by_cases ha : p a = Bool.true
      · simp [ha] at hl
        rcases List.mem_cons.mp hx with rfl | htail
        · exact ha
        · exact ih hl htail
      · have haf : p a = Bool.false := Bool.eq_false_iff.mpr ha
        simp [haf] at hl; omega
  exact go (List.finRange N) (by simpa using h) t (List.mem_finRange t)

theorem countP_finRange_inc {N : Nat} (p q : Fin N → Bool) (t₀ : Fin N)
    (hp0 : p t₀ = Bool.false) (hq0 : q t₀ = Bool.true)
    (hother : ∀ t, t ≠ t₀ → q t = p t) :
    (List.finRange N).countP q = (List.finRange N).countP p + 1 := by
  have go : ∀ (l : List (Fin N)), l.Nodup → t₀ ∈ l → l.countP q = l.countP p + 1 := by
    intro l hnd hmem
    induction l with
    | nil => cases hmem
    | cons a as ih =>
      rw [List.nodup_cons] at hnd
      rcases List.mem_cons.mp hmem with rfl | htail
      · have hrest : as.countP q = as.countP p := by
          apply List.countP_congr; intro x hx
          simp [hother x (fun eq => hnd.1 (eq ▸ hx))]
        simp [hp0, hq0, hrest]
      · have hne : a ≠ t₀ := fun eq => hnd.1 (eq ▸ htail)
        simp [List.countP_cons, hother a hne, ih hnd.2 htail]; omega
  exact go (List.finRange N) (List.nodup_finRange N) (List.mem_finRange t₀)

theorem countP_finRange_eq {N : Nat} {p q : Fin N → Bool} (h : ∀ t, p t = q t) :
    (List.finRange N).countP p = (List.finRange N).countP q := by
  apply List.countP_congr; intro t _; simp [h t]

theorem counter_value_snoc (init : Counter → Nat) (tr : Trace) (ae : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [ae]) c =
      match ae.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
                  else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rfl

/-- Single flat classification of every emission appearing in `roleGroups`. -/
inductive EmKind (a : Agent) (em : Emission) : Prop where
  | markerRel (p : Addr) (r : Fin 4) (hp : p.space = .global r.val) (ha : a.rankOf = r.val)
      (hm : isMarkerRegion p.region = Bool.true) (h : em = relEm a p)
  | markerAcq (p : Addr) (r : Fin 4) (n : Nat) (hp : p.space = .global r.val) (ha : a.rankOf = r.val)
      (hm : isMarkerRegion p.region = Bool.true) (h : em = acqEm a p n)
  | k11SendWait (n dst src : Fin 2) (e : Fin 2)
      (ha : a = k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (h : em = (k11Send (rankAt n src) e dst).1)
  | k11SendSet (n dst src : Fin 2) (e : Fin 2)
      (ha : a = k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (h : em = k11SendSetEm n dst src e)
  | k11RecvWait (n dst src : Fin 2) (e : Fin 2)
      (ha : a = k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (h : em = k11RecvWaitEm n dst src e)
  | k11RecvSet (n dst src : Fin 2) (e : Fin 2)
      (ha : a = k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (h : em = k11RecvSetEm n dst src e)
  | phaseArrive (r : Fin 4) (e : Fin 2) (t : Fin 128) (ha : a = k11Lane r e t) (h : em = (k11Arrive r e t).1)
  | phaseWait (r : Fin 4) (e : Fin 2) (t : Fin 128) (ha : a = k11Lane r e t) (h : em = (k11Wait r e t).1)
  | fenceGpu (r : Fin 4) (ha : a = reduceStream r) (h : em = ⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩)
  | k12Init (r : Fin 4) (ha : a = WorldBarrier.issuer r) (h : em = ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩)
  | waitDel (r : Fin 4) (q : Fin 4) (ha : a = WorldBarrier.proxy r) (h : em = ⟨WorldBarrier.proxy r, waitFor q, .noValue⟩)
  | worldArrive (r : Fin 4) (ha : a = WorldBarrier.proxy r) (h : em = ⟨WorldBarrier.proxy r, WorldBarrier.arrive, .noValue⟩)
  | worldWait (r : Fin 4) (ha : a = WorldBarrier.proxy r) (h : em = ⟨WorldBarrier.proxy r, waitAll, .noValue⟩)

theorem roleGroups_emKind {rl : Role} {pc : Nat} {h : Emission} {t : List Emission} {em : Emission}
    (hg : (roleGroups rl)[pc]? = some (h, t)) (hmem : em ∈ h :: t) :
    EmKind (agentOf rl) em := by
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; simp at hmem; subst hmem
    · exact .markerRel (k11Start r 0) r rfl rfl rfl rfl
    · exact .markerAcq (k11Done r 0) r 128 rfl rfl rfl rfl
    · exact .markerRel (k11Start r 1) r rfl rfl rfl rfl
    · exact .markerAcq (k11Done r 1) r 128 rfl rfl rfl rfl
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; simp at hmem; subst hmem
    · exact .markerAcq (k11Done r 0) r 128 rfl rfl rfl rfl
    · exact .markerRel (k12Start r) r rfl rfl rfl rfl
    · exact .markerAcq (k12Issued r) r 1 rfl rfl rfl rfl
    · exact .markerAcq (k11Done r 1) r 128 rfl rfl rfl rfl
    · exact .fenceGpu r rfl rfl
    · exact .markerRel (redDone r) r rfl rfl rfl rfl
  | issuer r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; simp at hmem; subst hmem
    · exact .markerAcq (k12Start r) r 1 rfl rfl rfl rfl
    · exact .k12Init r rfl rfl
    · exact .markerRel (k12Issued r) r rfl rfl rfl rfl
    · exact .markerAcq (FourStream.marker r) r 1 rfl rfl rfl rfl
  | proxy r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; simp at hmem; subst hmem
    · exact .markerAcq (redDone r) r 1 rfl rfl rfl rfl
    · exact .waitDel r 0 rfl rfl
    · exact .waitDel r 1 rfl rfl
    · exact .waitDel r 2 rfl rfl
    · exact .waitDel r 3 rfl rfl
    · exact .worldArrive r rfl rfl
    · exact .worldWait r rfl rfl
    · exact .markerRel (FourStream.marker r) r rfl rfl rfl rfl
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2
    · simp only [hu, dif_pos] at hg
      rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      all_goals obtain ⟨rfl, rfl⟩ := hg
      · simp at hmem; subst hmem; exact .markerAcq (k11Start r e) r 1 rfl rfl rfl rfl
      · rcases List.mem_cons.mp hmem with rfl | h2
        · exact .k11SendWait (node r) ⟨u.val, hu⟩ (localRank r) e (by simp [agentOf, rankAt_node_local])
            (by simp [k11Send, rankAt_node_local])
        · simp at h2; subst h2
          exact .k11SendSet (node r) ⟨u.val, hu⟩ (localRank r) e (by simp [agentOf, rankAt_node_local])
            (by simp [k11SendSetEm, rankAt_node_local])
      · rcases List.mem_cons.mp hmem with rfl | h2
        · exact .k11RecvWait (node r) (localRank r) ⟨u.val, hu⟩ e (by simp [agentOf, rankAt_node_local])
            (by simp [k11RecvWaitEm, rankAt_node_local])
        · simp at h2; subst h2
          exact .k11RecvSet (node r) (localRank r) ⟨u.val, hu⟩ e (by simp [agentOf, rankAt_node_local])
            (by simp [k11RecvSetEm, rankAt_node_local])
      · simp at hmem; subst hmem; exact .phaseArrive r e u rfl rfl
      · simp at hmem; subst hmem; exact .phaseWait r e u rfl rfl
      · simp at hmem; subst hmem; exact .markerRel (k11Done r e) r rfl rfl rfl rfl
    · simp only [hu, dif_neg, not_false_eq_true] at hg
      rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      all_goals obtain ⟨rfl, rfl⟩ := hg; simp at hmem; subst hmem
      · exact .markerAcq (k11Start r e) r 1 rfl rfl rfl rfl
      · exact .phaseArrive r e u rfl rfl
      · exact .phaseWait r e u rfl rfl
      · exact .markerRel (k11Done r e) r rfl rfl rfl rfl

/-- Classification of every occurrence in `s.history`. -/
def SegClassified (s : Config Nat) (o : Occurrence) : Prop :=
  match o with
  | .segment a rd wr =>
      ∃ rl pc, a = agentOf rl ∧ rd = segReads rl pc ∧ wr = segWrites rl pc ∧
        2 * pc + 1 ≤ stageOf s rl
  | .issued a em =>
      ∃ rl pc h t, a = agentOf rl ∧ (roleGroups rl)[pc]? = some (h, t) ∧
        2 * pc + 2 ≤ stageOf s rl ∧ em ∈ h :: t
  | .delivered a tr _ =>
      ∃ r : Fin 4, a = WorldBarrier.issuer r ∧ tr = transfer r ∧ 4 ≤ stageOf s (.issuer r)

theorem emKind_not_delivered_bump {a em} (hk : EmKind a em) (b : Bump)
    (hb : em.event.bump? = some b) (r : Fin 4) :
    b.counter ≠ .delivered (WorldBarrier.issuer r) := by
  cases hk with
  | markerRel _ _ _ _ _ h | k11SendSet _ _ _ _ _ h | k11RecvSet _ _ _ _ _ h
  | phaseArrive _ _ _ _ h | worldArrive _ _ h =>
    subst h; simp [relEm, k11SendSetEm, k11RecvSetEm, k11Arrive, WorldBarrier.arrive, Event.bump?] at hb
    subst hb; simp
  | markerAcq _ _ _ _ _ _ h | k11SendWait _ _ _ _ _ h | k11RecvWait _ _ _ _ _ h
  | phaseWait _ _ _ _ h | fenceGpu _ _ h | k12Init _ _ h | waitDel _ _ _ h | worldWait _ _ h =>
    subst h; simp [acqEm, k11Send, k11RecvWaitEm, k11Wait, waitFor, waitAll, Event.bump?] at hb

theorem classified_extends_marker {s : Config Nat} {o : Occurrence} (hc : SegClassified s o)
    (p : Addr) (hm : isMarkerRegion p.region = Bool.true) :
    o.extendsRelease (.word p) := by
  cases o with
  | segment a rd wr =>
    intro k m hacc hwr
    rcases hc with ⟨rl, pc, _, rfl, rfl, _⟩
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    cases rl with
    | main r =>
      rcases pc with _ | _ | _ | _
      · rcases hacc with rfl | rfl <;> simp [isMarkerRegion, SerialCopy.scatter] at hm
      · cases hacc
      · rcases hacc with rfl | rfl <;> simp [isMarkerRegion, SerialCopy.scatter] at hm
      · cases hacc
    | k11 _ _ _ => cases hacc
    | reduce r =>
      rcases pc with _ | _ | _ | _ | _ | _ | _
      · cases hacc
      · obtain rfl : p = partialSlot r (target r 0) := hacc; simp [isMarkerRegion, partialSlot] at hm
      · cases hacc
      · cases hacc
      · obtain rfl : p = partialSlot r (target r 1) := hacc; simp [isMarkerRegion, partialSlot] at hm
      · obtain rfl : p = ownSlot r := hacc; simp [isMarkerRegion, ownSlot] at hm
      · cases hacc
    | issuer r =>
      rcases pc with _ | _ | _ | _ | _ | _
      · cases hacc
      · cases hacc
      · cases hacc
      · cases hacc
      · obtain rfl : p = FinalFour.output r := hacc; simp [isMarkerRegion, FinalFour.output] at hm
      · cases hacc
    | proxy _ => cases hacc
  | delivered a tr start =>
    intro k m hacc _
    rcases hc with ⟨r, _, rfl, _⟩
    simp [Occurrence.access, Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    fin_cases r <;> simp [isMarkerRegion, dstOf] at hm
  | issued a em =>
    intro k m hacc hwr
    rcases hc with ⟨rl, pc, h, t, rfl, hg, _, hmem⟩
    cases roleGroups_emKind hg hmem with
    | markerRel q _ _ _ _ he =>
      subst he; simp [Occurrence.access, relEm, Event.accesses, Bump.accesses, SignalOp.kind] at hacc
      obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .gpu, .release, rfl⟩
    | markerAcq q _ _ _ _ _ he =>
      subst he; simp [Occurrence.access, acqEm, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
    | k11SendWait _ _ _ _ _ he =>
      subst he; simp [Occurrence.access, k11Send, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
    | k11SendSet _ _ _ _ _ he =>
      subst he; simp [Occurrence.access, k11SendSetEm, Event.accesses, Bump.accesses] at hacc
      obtain ⟨_, rfl, _⟩ := hacc; simp [isMarkerRegion, NativeWorld.flag, NativeSite.word] at hm
    | k11RecvWait _ _ _ _ _ he =>
      subst he; simp [Occurrence.access, k11RecvWaitEm, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hwr
    | k11RecvSet _ _ _ _ _ he =>
      subst he; simp [Occurrence.access, k11RecvSetEm, Event.accesses, Bump.accesses] at hacc
      obtain ⟨_, rfl, _⟩ := hacc; simp [isMarkerRegion, NativeWorld.flag, NativeSite.word] at hm
    | phaseArrive _ _ _ _ he => subst he; simp [Occurrence.access, k11Arrive, Event.accesses, Bump.accesses] at hacc
    | phaseWait _ _ _ _ he => subst he; simp [Occurrence.access, k11Wait, Event.accesses] at hacc
    | fenceGpu _ _ he => subst he; simp [Occurrence.access, Event.accesses] at hacc
    | k12Init r _ he =>
      subst he; simp [Occurrence.access, Event.accesses, transfer_nbi, transfer_src] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hwr
    | waitDel _ _ _ he => subst he; simp [Occurrence.access, waitFor, Event.accesses] at hacc
    | worldArrive _ _ he => subst he; simp [Occurrence.access, WorldBarrier.arrive, Event.accesses, Bump.accesses] at hacc
    | worldWait _ _ he => subst he; simp [Occurrence.access, waitAll, Event.accesses] at hacc

/-! ## 2. Full inductive reachability invariant `Inv` -/

structure Inv (tma : Bool) (x : Inputs) (w : CellWrites) (s : Config Nat) : Prop where
  lin : LinearInv (launch tma w) s
  -- Marker cell values
  k11StartVal : ∀ r e, (s.mem.cell (k11Start r e)).readAs .nat =
    some (if 2 * (2 * e.val) + 2 ≤ stageOf s (.main r) then 1 else 0)
  k11DoneVal : ∀ r e, (s.mem.cell (k11Done r e)).readAs .nat = some (k11DoneCount s r e)
  k12StartVal : ∀ r, (s.mem.cell (k12Start r)).readAs .nat =
    some (if 4 ≤ stageOf s (.reduce r) then 1 else 0)
  k12IssuedVal : ∀ r, (s.mem.cell (k12Issued r)).readAs .nat =
    some (if 6 ≤ stageOf s (.issuer r) then 1 else 0)
  redDoneVal : ∀ r, (s.mem.cell (redDone r)).readAs .nat =
    some (if 12 ≤ stageOf s (.reduce r) then 1 else 0)
  markerVal : ∀ r, (s.mem.cell (FourStream.marker r)).readAs .nat =
    some (if 16 ≤ stageOf s (.proxy r) then 1 else 0)
  -- K11 flag 5-state machine
  flagOrder : ∀ n dst src,
    (6 ≤ stageOf s (k11RecvRole n dst src 0) → 4 ≤ stageOf s (k11SendRole n dst src 0)) ∧
    (4 ≤ stageOf s (k11SendRole n dst src 1) → 6 ≤ stageOf s (k11RecvRole n dst src 0)) ∧
    (6 ≤ stageOf s (k11RecvRole n dst src 1) → 4 ≤ stageOf s (k11SendRole n dst src 1))
  flagVal : ∀ n dst src,
    let s0 := decide (4 ≤ stageOf s (k11SendRole n dst src 0))
    let c0 := decide (6 ≤ stageOf s (k11RecvRole n dst src 0))
    let s1 := decide (4 ≤ stageOf s (k11SendRole n dst src 1))
    let c1 := decide (6 ≤ stageOf s (k11RecvRole n dst src 1))
    (s.mem.cell (NativeWorld.flag n dst src)).readAs .nat =
      some (if (s0 && !c0) || (s1 && !c1) then 1 else 0)
  -- Transfers & deliveries
  initExact : ∀ r, initCount s r = if 4 ≤ stageOf s (.issuer r) then 1 else 0
  delBound : ∀ r, delCount tma w s r ≤ 1
  delLeInit : ∀ r, delCount tma w s r = 1 → 4 ≤ stageOf s (.issuer r)
  pendExact : ∀ r : Fin 4, (∃ o ∈ s.pending, o.transfer = transfer r) ↔
    (4 ≤ stageOf s (.issuer r) ∧ delCount tma w s r = 0)
  pendInfo : ∀ o ∈ s.pending, ∃ r : Fin 4,
    o.owner = WorldBarrier.issuer r ∧ o.transfer = transfer r ∧
    4 ≤ stageOf s (.issuer r) ∧ delCount tma w s r = 0 ∧
    o.values = some [bf16Payload (expected x r 0)]
  pendNodup : ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending, o₁.transfer = o₂.transfer → o₁ = o₂
  -- Stage causal preconditions
  k11StartCausal : ∀ r e t, 2 ≤ stageOf s (.k11 r e t) → 2 * (2 * e.val) + 2 ≤ stageOf s (.main r)
  mainDoneCausal : ∀ r e, (if e.val = 0 then 4 else 8) ≤ stageOf s (.main r) →
    ∀ t : Fin 128, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r e t)
  redK11Causal : ∀ r e, (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r) →
    ∀ t : Fin 128, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r e t)
  k12StartCausal : ∀ r, 2 ≤ stageOf s (.issuer r) → 4 ≤ stageOf s (.reduce r)
  k12IssuedCausal : ∀ r, 6 ≤ stageOf s (.reduce r) → 6 ≤ stageOf s (.issuer r)
  redDoneCausal : ∀ r, 2 ≤ stageOf s (.proxy r) → 12 ≤ stageOf s (.reduce r)
  waitForCausal : ∀ r (q : Fin 4), 2 * (q.val + 2) ≤ stageOf s (.proxy r) → delCount tma w s q = 1
  markerCausal : ∀ r, 8 ≤ stageOf s (.issuer r) → 16 ≤ stageOf s (.proxy r)
  -- Physical payload values
  inputVal : ∀ r d, s.mem.cell (SerialCopy.input r d) = bf16Payload (x r d)
  scatterVal : ∀ r e d, 2 * (2 * e.val) + 1 ≤ stageOf s (.main r) →
    s.mem.cell (SerialCopy.scatter (rankAt (node r) d) (target r e) (localRank r)) =
      bf16Payload (x r (rankAt (target r e) d))
  rs0Val : ∀ r, 3 ≤ stageOf s (.reduce r) →
    s.mem.cell (partialSlot r (target r 0)) = bf16Payload (expected x r 0)
  rs1Val : ∀ r, 9 ≤ stageOf s (.reduce r) →
    s.mem.cell (partialSlot r (target r 1)) = bf16Payload (expected x r 1)
  ownVal : ∀ r, 11 ≤ stageOf s (.reduce r) →
    s.mem.cell (ownSlot r) = bf16Payload (expected x r 1)
  dstVal : ∀ r, delCount tma w s r = 1 →
    s.mem.cell (dstOf r) = bf16Payload (expected x r 0)
  outVal : ∀ r, 9 ≤ stageOf s (.issuer r) →
    s.mem.cell (FinalFour.output r) = bf16Payload (SignedOutputs.result x r)
  -- History classification & exact index-order witnesses for DRF
  histClass : ∀ o ∈ s.history, SegClassified s o
  segRec : ∀ (rl : Role) (pc : Nat), 2 * pc + 1 ≤ stageOf s rl →
    ∃ i : Nat, s.history[i]? = some (.segment (agentOf rl) (segReads rl pc) (segWrites rl pc))
  evRec : ∀ (rl : Role) (pc : Nat) (h : Emission) (t : List Emission),
    (roleGroups rl)[pc]? = some (h, t) → 2 * pc + 2 ≤ stageOf s rl →
    ∀ em ∈ h :: t, ∃ i : Nat, s.history[i]? = some (.issued (agentOf rl) em)
  -- Causal index witnesses
  wMainStart : ∀ (r : Fin 4) (e : Fin 2), 2 * (2 * e.val) + 2 ≤ stageOf s (.main r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) ∧
      s.history[j]? = some (.issued (mainHost r) (relEm (mainHost r) (k11Start r e)))
  wK11Start : ∀ (r : Fin 4) (e : Fin 2) (t : Fin 128), 2 ≤ stageOf s (.k11 r e t) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (mainHost r) (relEm (mainHost r) (k11Start r e))) ∧
      s.history[j]? = some (.issued (k11Lane r e t) (acqEm (k11Lane r e t) (k11Start r e) 1))
  wK11Send : ∀ (n dst src e : Fin 2), 4 ≤ stageOf s (k11SendRole n dst src e) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩)
        (acqEm (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (k11Start (rankAt n src) e) 1)) ∧
      s.history[j]? = some (.issued (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (k11SendSetEm n dst src e)) ∧
      (¬ 6 ≤ stageOf s (k11RecvRole n dst src e) →
        ∀ (k : Nat) (o : Occurrence), j < k → s.history[k]? = some o → o.extendsRelease (.word (NativeWorld.flag n dst src)))
  wK11Recv : ∀ (n dst src e : Fin 2), 6 ≤ stageOf s (k11RecvRole n dst src e) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (k11Lane (rankAt n src) e ⟨dst.val, by omega⟩) (k11SendSetEm n dst src e)) ∧
      s.history[j]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11RecvWaitEm n dst src e)) ∧
      (∀ (k : Nat) (o : Occurrence), i < k → k < j → s.history[k]? = some o → o.extendsRelease (.word (NativeWorld.flag n dst src)))
  wK11DoneRel : ∀ (n dst src e : Fin 2), 12 ≤ stageOf s (k11RecvRole n dst src e) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11RecvWaitEm n dst src e)) ∧
      s.history[j]? = some (.issued (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩)
        (relEm (k11Lane (rankAt n dst) e ⟨src.val, by omega⟩) (k11Done (rankAt n dst) e)))
  wRedK11 : ∀ (r : Fin 4) (e : Fin 2), (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r) →
    ∃ j : Nat, s.history[j]? = some (.issued (reduceStream r) (acqEm (reduceStream r) (k11Done r e) 128)) ∧
      ∀ src : Fin 2, ∃ i : Nat, i < j ∧
        s.history[i]? = some (.issued (k11Lane r e ⟨src.val, by omega⟩)
          (relEm (k11Lane r e ⟨src.val, by omega⟩) (k11Done r e)))
  wRedSeg : ∀ (r : Fin 4) (e : Fin 2), (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (reduceStream r) (acqEm (reduceStream r) (k11Done r e) 128)) ∧
      s.history[j]? = some (.segment (reduceStream r) (localReduceReads r e) (localReduceWrites r e))
  wK12Rel : ∀ (r : Fin 4), 4 ≤ stageOf s (.reduce r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.segment (reduceStream r) (localReduceReads r 0) (localReduceWrites r 0)) ∧
      s.history[j]? = some (.issued (reduceStream r) (relEm (reduceStream r) (k12Start r)))
  wK12Acq : ∀ (r : Fin 4), 2 ≤ stageOf s (.issuer r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (reduceStream r) (relEm (reduceStream r) (k12Start r))) ∧
      s.history[j]? = some (.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (k12Start r) 1))
  wK12Init : ∀ (r : Fin 4), 4 ≤ stageOf s (.issuer r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (WorldBarrier.issuer r) (acqEm (WorldBarrier.issuer r) (k12Start r) 1)) ∧
      s.history[j]? = some (.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩)
  wRedDoneRel : ∀ (r : Fin 4), 12 ≤ stageOf s (.reduce r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) ∧
      s.history[j]? = some (.issued (reduceStream r) (relEm (reduceStream r) (redDone r)))
  wRedDoneAcq : ∀ (r : Fin 4), 2 ≤ stageOf s (.proxy r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (reduceStream r) (relEm (reduceStream r) (redDone r))) ∧
      s.history[j]? = some (.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1))
  wDel : ∀ (r : Fin 4), delCount tma w s r = 1 →
    ∃ (i start : Nat), s.history[i]? = some (.delivered (WorldBarrier.issuer r) (transfer r) start) ∧
      ∀ (k : Nat) (o : Occurrence), i < k → s.history[k]? = some o → o.extendsRelease (.delivered (WorldBarrier.issuer r))
  wWaitPeer : ∀ (r : Fin 4), 2 * ((peer r).val + 2) ≤ stageOf s (.proxy r) →
    ∃ (i j start : Nat), i < j ∧
      s.history[i]? = some (.delivered (WorldBarrier.issuer (peer r)) (transfer (peer r)) start) ∧
      s.history[j]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩)
  wProxyRel : ∀ (r : Fin 4), 16 ≤ stageOf s (.proxy r) →
    ∃ i₁ i₂ j : Nat, i₁ < j ∧ i₂ < j ∧
      s.history[i₁]? = some (.issued (WorldBarrier.proxy r) (acqEm (WorldBarrier.proxy r) (redDone r) 1)) ∧
      s.history[i₂]? = some (.issued (WorldBarrier.proxy r) ⟨WorldBarrier.proxy r, waitFor (peer r), .noValue⟩) ∧
      s.history[j]? = some (.issued (WorldBarrier.proxy r) (FourStream.release r))
  wMarkerAcq : ∀ (r : Fin 4), 8 ≤ stageOf s (.issuer r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (WorldBarrier.proxy r) (FourStream.release r)) ∧
      s.history[j]? = some (.issued (WorldBarrier.issuer r) (FourStream.acquire r))
  wFinal : ∀ (r : Fin 4), 9 ≤ stageOf s (.issuer r) →
    ∃ i j : Nat, i < j ∧
      s.history[i]? = some (.issued (WorldBarrier.issuer r) (FourStream.acquire r)) ∧
      s.history[j]? = some (FinalFour.occurrence r)
  -- Uniqueness of payload-accessing occurrences
  uniqMain : ∀ (r : Fin 4) (e : Fin 2) (i j : Nat),
    s.history[i]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) →
    s.history[j]? = some (.segment (mainHost r) (scatterReads r e) (scatterWrites r e)) → i = j
  uniqRed : ∀ (r : Fin 4) (e : Fin 2) (i j : Nat),
    s.history[i]? = some (.segment (reduceStream r) (localReduceReads r e) (localReduceWrites r e)) →
    s.history[j]? = some (.segment (reduceStream r) (localReduceReads r e) (localReduceWrites r e)) → i = j
  uniqCopy : ∀ (r : Fin 4) (i j : Nat),
    s.history[i]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) →
    s.history[j]? = some (.segment (reduceStream r) (localCopyReads r) (localCopyWrites r)) → i = j
  uniqInit : ∀ (r : Fin 4) (i j : Nat),
    s.history[i]? = some (.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩) →
    s.history[j]? = some (.issued (WorldBarrier.issuer r) ⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩) → i = j
  uniqDel : ∀ (r : Fin 4) (i j s₁ s₂ : Nat),
    s.history[i]? = some (.delivered (WorldBarrier.issuer r) (transfer r) s₁) →
    s.history[j]? = some (.delivered (WorldBarrier.issuer r) (transfer r) s₂) → i = j
  uniqFinal : ∀ (r : Fin 4) (i j : Nat),
    s.history[i]? = some (FinalFour.occurrence r) →
    s.history[j]? = some (FinalFour.occurrence r) → i = j

theorem Inv.delCount_eq_countP {tma x w s} (inv : Inv tma x w s) (r : Fin 4) :
    s.trace.countP (fun ae => decide (ae.2 = .complete (transfer r))) = delCount tma w s r := by
  have htrGood : ∀ y ∈ s.trace, ∀ b, y.2.bump? = some b →
      b.counter = .delivered (WorldBarrier.issuer r) →
      y.2 = .complete (transfer r) ∧ b = ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
    intro y hy b hb hbc
    obtain ⟨o', ho', hy'⟩ := List.mem_filterMap.mp hy
    rcases inv.lin.histEvent o' ho' y.1 y.2 hy' with ⟨rl', pc', h', t', _, hg', _, em', hm', _, he'⟩ | ⟨q, _, hq, _⟩
    · exact absurd hbc (emKind_not_delivered_bump (roleGroups_emKind hg' hm') b (he' ▸ hb) r)
    · rw [hq] at hb; simp [Event.bump?, transfer_completion] at hb; subst hb
      have hqr : q = r := Fin.ext (congrArg Agent.rankOf (Counter.delivered.inj hbc))
      subst hqr; exact ⟨hq, rfl⟩
  have go : ∀ (tr : Trace) (n : Nat),
      (∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter = .delivered (WorldBarrier.issuer r) →
        y.2 = .complete (transfer r) ∧ b = ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩) →
      tr.foldl (fun k y => match y.2.bump? with
        | some b => if b.counter = .delivered (WorldBarrier.issuer r) then b.op.apply k b.amount else k
        | none => k) n = n + tr.countP (fun y => decide (y.2 = .complete (transfer r))) := by
    intro tr n hg; induction tr generalizing n with
    | nil => simp
    | cons y ys ih =>
      simp only [List.foldl_cons, List.countP_cons]
      have hrest := fun z hz => hg z (List.mem_cons_of_mem _ hz)
      by_cases hc : y.2 = .complete (transfer r)
      · have hb : y.2.bump? = some ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
          rw [hc]; simp [Event.bump?, transfer_completion]
        rw [hb]; dsimp only; rw [if_pos rfl, if_pos (decide_eq_true hc)]
        change List.foldl _ (n + 1) ys = _
        rw [ih (n + 1) hrest]; omega
      · have hnb : (match y.2.bump? with
          | some b => if b.counter = .delivered (WorldBarrier.issuer r) then b.op.apply n b.amount else n
          | none => n) = n := by
          cases hb : y.2.bump? with
          | none => rfl
          | some b =>
            by_cases hbc : b.counter = .delivered (WorldBarrier.issuer r)
            · exact absurd (hg y (List.mem_cons_self ..) b hb hbc).1 hc
            · simp [hbc]
        rw [hnb, if_neg (by simp [hc]), ih n hrest]; simp
  have := go s.trace 0 htrGood
  simpa [delCount, Counter.value, Launch.initialCount, launch] using this.symm

theorem Inv.inFlight_iff {tma x w s} (inv : Inv tma x w s) (p : Addr) :
    InFlight s.trace p ↔ ∃ r : Fin 4, p = dstOf r ∧ 4 ≤ stageOf s (.issuer r) ∧ delCount tma w s r = 0 := by
  constructor
  · rintro ⟨tr, hpend, hdst⟩
    unfold Transfer.pending at hpend
    have hpos : 0 < s.trace.countP (fun ae => decide (ae.2 = .initiate tr)) := by omega
    obtain ⟨ae, hae, hdec⟩ := List.countP_pos_iff.mp hpos
    have heq : ae.2 = .initiate tr := of_decide_eq_true hdec
    obtain ⟨o, ho, hoev⟩ := List.mem_filterMap.mp hae
    rcases inv.lin.histEvent o ho ae.1 ae.2 hoev with ⟨rl, pc, h, t, _, hg, _, em, hmem, _, hem⟩ | ⟨r, _, hc, _⟩
    · have ⟨r, htr⟩ : ∃ r : Fin 4, tr = transfer r := by
        cases roleGroups_emKind hg hmem with
        | k12Init r _ he => subst he; rw [heq] at hem; cases hem; exact ⟨r, rfl⟩
        | markerRel _ _ _ _ _ he | markerAcq _ _ _ _ _ _ he | k11SendWait _ _ _ _ _ he
        | k11SendSet _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he
        | phaseArrive _ _ _ _ he | phaseWait _ _ _ _ he | fenceGpu _ _ he
        | waitDel _ _ _ he | worldArrive _ _ he | worldWait _ _ he =>
          subst he; rw [heq] at hem
          simp [relEm, acqEm, k11Send, k11SendSetEm, k11RecvWaitEm, k11RecvSetEm,
            k11Arrive, k11Wait, waitFor, WorldBarrier.arrive, waitAll] at hem
      subst htr
      have hp : p = dstOf r := by simpa [transfer_dst] using hdst
      rw [inv.delCount_eq_countP r] at hpend
      change initCount s r - delCount tma w s r > 0 at hpend
      rw [inv.initExact r] at hpend
      split_ifs at hpend with h4
      · exact ⟨r, hp, h4, by omega⟩
      · omega
    · rw [heq] at hc; cases hc
  · rintro ⟨r, rfl, h4, h0⟩
    refine ⟨transfer r, ?_, by simp [transfer_dst]⟩
    unfold Transfer.pending
    rw [inv.delCount_eq_countP r]
    change initCount s r - delCount tma w s r > 0
    rw [inv.initExact r, if_pos h4, h0]; decide

theorem Inv.not_inFlight_non_p2p {tma x w s} (inv : Inv tma x w s) {p : Addr}
    (hne : p.region.name ≠ "p2p") : ¬ InFlight s.trace p := by
  intro h
  obtain ⟨r, rfl, _, _⟩ := (inv.inFlight_iff p).mp h
  fin_cases r <;> exact hne rfl

theorem Inv.not_inFlight_ownSlot {tma x w s} (inv : Inv tma x w s) (r : Fin 4) :
    ¬ InFlight s.trace (ownSlot r) := by
  intro h
  obtain ⟨q, hq, _, _⟩ := (inv.inFlight_iff (ownSlot r)).mp h
  exact dstOf_ne_ownSlot q r hq.symm

/-! ## 3. Lifting helpers, `inv_init`, `inv_step_segment`, and `inv_step_deliver` -/

theorem getElem?_append_left_some {α : Type} {l₁ l₂ : List α} {i : Nat} {x : α}
    (h : l₁[i]? = some x) : (l₁ ++ l₂)[i]? = some x := by
  have hlt : i < l₁.length := (List.getElem?_eq_some_iff.mp h).1
  rwa [List.getElem?_append_left hlt]

theorem getElem?_snoc_self {α : Type} (l : List α) (x : α) : (l ++ [x])[l.length]? = some x := by
  simp

theorem getElem?_snoc_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt] at h; exact Or.inl ⟨hlt, h⟩
  · rw [List.getElem?_append_right (by omega)] at h
    have heq : i = l.length := by
      have hlen := (List.getElem?_eq_some_iff.mp h).1; simp at hlen; omega
    subst heq; simp at h; exact Or.inr ⟨rfl, h.symm⟩

theorem getElem?_snoc2_cases {α : Type} {l : List α} {x y z : α} {i : Nat}
    (h : ((l ++ [x]) ++ [y])[i]? = some z) :
    (i < l.length ∧ l[i]? = some z) ∨ (i = l.length ∧ z = x) ∨ (i = l.length + 1 ∧ z = y) := by
  rcases getElem?_snoc_cases h with ⟨hlt, h1⟩ | ⟨rfl, rfl⟩
  · rcases getElem?_snoc_cases h1 with h0 | ⟨rfl, rfl⟩
    · exact Or.inl h0
    · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  · simp at *

theorem segClassified_mono {s t : Config Nat} {o : Occurrence}
    (hm : ∀ rl, stageOf s rl ≤ stageOf t rl) (hc : SegClassified s o) : SegClassified t o := by
  cases o with
  | segment a rd wr =>
    rcases hc with ⟨rl, pc, ha, hr, hw, hle⟩
    exact ⟨rl, pc, ha, hr, hw, le_trans hle (hm rl)⟩
  | issued a em =>
    rcases hc with ⟨rl, pc, h, tl, ha, hg, hle, hmem⟩
    exact ⟨rl, pc, h, tl, ha, hg, le_trans hle (hm rl), hmem⟩
  | delivered a tr start =>
    rcases hc with ⟨r, ha, ht, hle⟩
    exact ⟨r, ha, ht, le_trans hle (hm (.issuer r))⟩

theorem scatter_slots_ready {tma x w s} (inv : Inv tma x w s) (r : Fin 4) (iter : Fin 2)
    (hk11 : ∀ t : Fin 128, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r iter t))
    (q : Fin 2) :
    s.mem.cell (SerialCopy.scatter r (target r iter) q) =
      bf16Payload (x (rankAt (node r) q) (rankAt (target r iter) (localRank r))) := by
  have hrecv : 6 ≤ stageOf s (k11RecvRole (node r) (localRank r) q iter) := by
    have h12 := hk11 ⟨q.val, by omega⟩
    have hq2 : q.val < 2 := q.isLt
    simp only [hq2, if_true] at h12
    have hrr : k11RecvRole (node r) (localRank r) q iter = .k11 r iter ⟨q.val, by omega⟩ := by
      simp [k11RecvRole, rankAt_node_local]
    rw [hrr]; omega
  have hsend : 4 ≤ stageOf s (k11SendRole (node r) (localRank r) q iter) := by
    fin_cases iter
    · exact (inv.flagOrder (node r) (localRank r) q).1 hrecv
    · exact (inv.flagOrder (node r) (localRank r) q).2.2 hrecv
  have hmain : 2 * (2 * iter.val) + 2 ≤ stageOf s (.main (rankAt (node r) q)) :=
    inv.k11StartCausal (rankAt (node r) q) iter ⟨(localRank r).val, by omega⟩ (by
      have : k11SendRole (node r) (localRank r) q iter = .k11 (rankAt (node r) q) iter ⟨(localRank r).val, by omega⟩ := rfl
      rw [← this]; omega)
  have hsc := inv.scatterVal (rankAt (node r) q) iter (localRank r) (by omega)
  have htr : target (rankAt (node r) q) iter = target r iter := by
    simp [target, node_rankAt]
  simpa [node_rankAt, localRank_rankAt, rankAt_node_local, htr] using hsc

theorem localPayload_of_ready {tma x w s} (inv : Inv tma x w s) (r : Fin 4) (iter : Fin 2)
    (hk11 : ∀ t : Fin 128, (if t.val < 2 then 12 else 8) ≤ stageOf s (.k11 r iter t)) :
    localPayload tma r iter s.mem = some (expected x r iter) := by
  unfold localPayload
  rw [scatter_slots_ready inv r iter hk11 0, scatter_slots_ready inv r iter hk11 1]
  exact localWordFrom_expected tma x r iter

theorem finalPayload_of_ready {tma x w s} (inv : Inv tma x w s) (r : Fin 4)
    (h8 : 8 ≤ stageOf s (.issuer r)) :
    FinalFour.payload tma r s.mem = some (SignedOutputs.result x r) := by
  have hp16 := inv.markerCausal r h8
  have hr12 := inv.redDoneCausal r (by omega)
  have hdel := inv.waitForCausal r (peer r) (by have := (peer r).isLt; omega)
  have hown := inv.ownVal r (by omega)
  have hdst := inv.dstVal (peer r) hdel
  have hslot : ∀ k : Fin 2, readBF16 (s.mem.cell (FinalFour.slot r k)) = some (SignedOutputs.nodeResult x r k) := by
    intro k
    rcases finalSlot_cases r k with ⟨hk, haddr⟩ | ⟨hk, haddr⟩
    · rw [haddr, hown, read_written_word]
      subst hk; fin_cases r <;> rfl
    · rw [haddr, hdst, read_written_word]
      fin_cases r <;> fin_cases k <;> first | rfl | exact absurd rfl hk
  simp only [FinalFour.payload, wordFrom, hslot]
  exact SignedOutputs.final_fold tma _ _

theorem inv_init (tma : Bool) (x : Inputs) (w : CellWrites) (ambient : DistState) :
    Inv tma x w ((launch tma w).initial (setup x ambient)) := by
  let s₀ := (launch tma w).initial (setup x ambient)
  have hst0 : ∀ rl, stageOf s₀ rl = 0 := by
    intro rl; simp [s₀, stageOf, Launch.initial, launch, roleOf_agentOf]
  have hdel0 : ∀ r, delCount tma w s₀ r = 0 := by
    intro r; simp [delCount, s₀, Launch.initial, Machine.trace, Counter.value, Launch.initialCount, launch]
  have hinit0 : ∀ r, initCount s₀ r = 0 := by
    intro r; simp [initCount, s₀, Launch.initial, Machine.trace]
  have hdone0 : ∀ r e, k11DoneCount s₀ r e = 0 := by
    intro r e
    unfold k11DoneCount
    rw [List.countP_eq_zero]
    intro t _; simp only [hst0, decide_eq_true_eq]; split_ifs <;> omega
  change Inv tma x w s₀
  refine {
    lin := linear_reachable (.nil _)
    k11StartVal := fun r e => by
      change ((setup x ambient).cell (k11Start r e)).readAs .nat =
        some (if 2 * (2 * e.val) + 2 ≤ stageOf s₀ (.main r) then 1 else 0)
      rw [hst0, if_neg (by omega)]; exact setup_k11Start x ambient r e
    k11DoneVal := fun r e => by rw [hdone0]; exact setup_k11Done x ambient r e
    k12StartVal := fun r => by
      change ((setup x ambient).cell (k12Start r)).readAs .nat =
        some (if 4 ≤ stageOf s₀ (.reduce r) then 1 else 0)
      rw [hst0]; exact setup_k12Start x ambient r
    k12IssuedVal := fun r => by
      change ((setup x ambient).cell (k12Issued r)).readAs .nat =
        some (if 6 ≤ stageOf s₀ (.issuer r) then 1 else 0)
      rw [hst0]; exact setup_k12Issued x ambient r
    redDoneVal := fun r => by
      change ((setup x ambient).cell (redDone r)).readAs .nat =
        some (if 12 ≤ stageOf s₀ (.reduce r) then 1 else 0)
      rw [hst0]; exact setup_redDone x ambient r
    markerVal := fun r => by
      change ((setup x ambient).cell (FourStream.marker r)).readAs .nat =
        some (if 16 ≤ stageOf s₀ (.proxy r) then 1 else 0)
      rw [hst0]; exact setup_marker x ambient r
    flagOrder := fun n dst src => by simp [hst0]
    flagVal := fun n dst src => by
      change ((setup x ambient).cell (NativeWorld.flag n dst src)).readAs .nat = _
      simp only [hst0]
      exact setup_flags x ambient n dst src
    initExact := fun r => by rw [hinit0, hst0]; rfl
    delBound := fun r => by rw [hdel0]; omega
    delLeInit := fun r h => by rw [hdel0] at h; omega
    pendExact := fun r => by rw [hst0]; simp [s₀, Launch.initial]
    pendInfo := fun o ho => by simp [s₀, Launch.initial] at ho
    pendNodup := fun o₁ ho₁ => by simp [s₀, Launch.initial] at ho₁
    k11StartCausal := fun r e t h => by rw [hst0] at h; omega
    mainDoneCausal := fun r e h => by rw [hst0] at h; split_ifs at h <;> omega
    redK11Causal := fun r e h => by rw [hst0] at h; split_ifs at h <;> omega
    k12StartCausal := fun r h => by rw [hst0] at h; omega
    k12IssuedCausal := fun r h => by rw [hst0] at h; omega
    redDoneCausal := fun r h => by rw [hst0] at h; omega
    waitForCausal := fun r q h => by rw [hst0] at h; omega
    markerCausal := fun r h => by rw [hst0] at h; omega
    inputVal := fun r d => setup_input x ambient r d
    scatterVal := fun r e d h => by rw [hst0] at h; omega
    rs0Val := fun r h => by rw [hst0] at h; omega
    rs1Val := fun r h => by rw [hst0] at h; omega
    ownVal := fun r h => by rw [hst0] at h; omega
    dstVal := fun r h => by rw [hdel0] at h; omega
    outVal := fun r h => by rw [hst0] at h; omega
    histClass := fun o ho => by simp [s₀, Launch.initial] at ho
    segRec := fun rl pc h => by rw [hst0] at h; omega
    evRec := fun rl pc _ _ _ h => by rw [hst0] at h; omega
    wMainStart := fun r e h => by rw [hst0] at h; omega
    wK11Start := fun r e t h => by rw [hst0] at h; omega
    wK11Send := fun n dst src e h => by rw [hst0] at h; omega
    wK11Recv := fun n dst src e h => by rw [hst0] at h; omega
    wK11DoneRel := fun n dst src e h => by rw [hst0] at h; omega
    wRedK11 := fun r e h => by rw [hst0] at h; split_ifs at h <;> omega
    wRedSeg := fun r e h => by rw [hst0] at h; split_ifs at h <;> omega
    wK12Rel := fun r h => by rw [hst0] at h; omega
    wK12Acq := fun r h => by rw [hst0] at h; omega
    wK12Init := fun r h => by rw [hst0] at h; omega
    wRedDoneRel := fun r h => by rw [hst0] at h; omega
    wRedDoneAcq := fun r h => by rw [hst0] at h; omega
    wDel := fun r h => by rw [hdel0] at h; omega
    wWaitPeer := fun r h => by rw [hst0] at h; omega
    wProxyRel := fun r h => by rw [hst0] at h; omega
    wMarkerAcq := fun r h => by rw [hst0] at h; omega
    wFinal := fun r h => by rw [hst0] at h; omega
    uniqMain := fun _ _ _ _ h => by simp [s₀, Launch.initial] at h
    uniqRed := fun _ _ _ _ h => by simp [s₀, Launch.initial] at h
    uniqCopy := fun _ _ _ h => by simp [s₀, Launch.initial] at h
    uniqInit := fun _ _ _ h => by simp [s₀, Launch.initial] at h
    uniqDel := fun _ _ _ _ _ h => by simp [s₀, Launch.initial] at h
    uniqFinal := fun _ _ _ h => by simp [s₀, Launch.initial] at h
  }

/-! ### Preservation under `step.segment` -/

private theorem seg_not_mem_flag (rl : Role) (pc : Nat) (n dst src : Fin 2) :
    NativeWorld.flag n dst src ∉ segWrites rl pc := by
  intro h
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at h
    all_goals rcases h with h' | h' <;>
      exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [NativeWorld.flag, NativeSite.word, SerialCopy.scatter])
  | k11 _ _ _ => cases h
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at h
    all_goals exact absurd (congrArg (fun p : Addr => p.region.name) h) (by simp [NativeWorld.flag, NativeSite.word, partialSlot, ownSlot])
  | issuer r =>
    rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at h
    exact absurd (congrArg (fun p : Addr => p.region.name) h) (by simp [NativeWorld.flag, NativeSite.word, FinalFour.output])
  | proxy _ => cases h

private theorem scatter_addr_inj {r₁ r₂ : Fin 4} {e₁ e₂ d₁ d₂ : Fin 2}
    (h : SerialCopy.scatter (rankAt (node r₁) d₁) (target r₁ e₁) (localRank r₁) =
         SerialCopy.scatter (rankAt (node r₂) d₂) (target r₂ e₂) (localRank r₂)) :
    r₁ = r₂ ∧ e₁ = e₂ ∧ d₁ = d₂ := by
  have hsp : 2 * (r₁.val / 2) + d₁.val = 2 * (r₂.val / 2) + d₂.val := by
    simpa [SerialCopy.scatter, rankAt, node] using Space.global.inj (congrArg Addr.space h)
  have hoff : 2 * ((r₁.val / 2 + e₁.val + 1) % 2) + r₁.val % 2 =
              2 * ((r₂.val / 2 + e₂.val + 1) % 2) + r₂.val % 2 := by
    simpa [SerialCopy.scatter, target, node, localRank] using congrArg Addr.offset h
  have hr1 := r₁.isLt; have hr2 := r₂.isLt
  have he1 := e₁.isLt; have he2 := e₂.isLt
  have hd1 := d₁.isLt; have hd2 := d₂.isLt
  refine ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

private theorem seg_not_mem_region (rl : Role) (pc : Nat) {p : Addr}
    (h1 : p.region.name ≠ "scatter") (h2 : p.region.name ≠ "rs_per_node")
    (h3 : p.region.name ≠ "p2p") (h4 : p.region.name ≠ "output") :
    p ∉ segWrites rl pc := by
  intro h
  cases rl with
  | main r => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at h
              all_goals rcases h with rfl | rfl <;> exact h1 rfl
  | k11 _ _ _ => cases h
  | reduce r => rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at h
                all_goals subst h
                · exact h2 rfl
                · exact h2 rfl
                · exact h3 rfl
  | issuer r => rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at h
                subst h; exact h4 rfl
  | proxy _ => cases h

open private linear_step stageOf_update from bench.dist.tutorials.T06.Proofs.FullHost in
theorem inv_step_segment {tma : Bool} {x : Inputs} {w : CellWrites} {s : Config Nat}
    (inv : Inv tma x w s) {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((launch tma w).program a).segment pc)
    (owner : seg.agent = a)
    (acc : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt (launch tma w).symm a p ∧ ¬ InFlight s.trace p)
    (ran : seg.run s.mem = some mem) :
    Inv tma x w (Config.mk
      ⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩
      (Function.update s.pc a (((launch tma w).program a).next pc s.mem).cursor)) := by
  have lin' := linear_step inv.lin (step.segment atPC code owner acc ran)
  cases hro : roleOf a with
  | none => rw [inv.lin.pcOther a hro] at atPC; cases atPC
  | some rl =>
    have ha : a = agentOf rl := agentOf_of_roleOf hro
    subst ha
    have hpc := inv.lin.pcRole rl; rw [atPC] at hpc
    have hlt : pc ≤ (roleGroups rl).length := by
      unfold cursorAt at hpc
      by_cases hm : stageOf s rl % 2 = 0
      · simp only [hm, if_true] at hpc
        by_cases hl : stageOf s rl / 2 ≤ (roleGroups rl).length
        · simp only [hl, if_true, Option.some.injEq, Cursor.ready.injEq] at hpc; omega
        · simp [hl] at hpc
      · simp only [hm, if_false] at hpc
        cases hg : (roleGroups rl)[stageOf s rl / 2]? <;> simp [hg] at hpc
    have hst : stageOf s rl = 2 * pc :=
      cursorAt_inj rl (inv.lin.bound rl) (by omega) (hpc.symm.trans (cursorAt_even rl pc hlt).symm)
    have hnext : (((launch tma w).program (agentOf rl)).next pc s.mem).cursor = cursorAt rl (2 * pc + 1) := by
      simp only [launch, roleOf_agentOf]
      cases hg : (roleGroups rl)[pc]? with
      | none =>
        have hge : (roleGroups rl).length ≤ pc := List.getElem?_eq_none_iff.mp hg
        have heq : pc = (roleGroups rl).length := by omega
        subst heq; simp [Next.cursor, cursorAt_done]
      | some g => rcases g with ⟨h, tail⟩; simp [Next.cursor, cursorAt_odd_lt rl pc hg]
    have hsegEq : seg = roleSeg tma rl pc := by simpa [launch, roleOf_agentOf] using code
    have hreads : seg.reads s.mem = segReads rl pc := by rw [hsegEq]; exact roleSeg_reads tma rl pc s.mem
    have hwrites : seg.writes s.mem = segWrites rl pc := by rw [hsegEq]; exact roleSeg_writes tma rl pc s.mem
    let cfg' : Config Nat := Config.mk
      ⟨mem, s.history ++ [.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩
      (Function.update s.pc (agentOf rl) (((launch tma w).program (agentOf rl)).next pc s.mem).cursor)
    have hst' : ∀ rl', stageOf cfg' rl' = Function.update (stageOf s) rl (2 * pc + 1) rl' := by
      intro rl'; simp only [cfg', hnext]; exact stageOf_update (by omega) mem _ s.pending rl'
    have hmono : ∀ rl', stageOf s rl' ≤ stageOf cfg' rl' := by
      intro rl'; rw [hst' rl']; by_cases eq : rl' = rl
      · subst eq; simp [hst]
      · simp [eq]
    -- Even thresholds are unchanged by a segment step (2*pc -> 2*pc + 1)!
    have heven : ∀ rl' (k : Nat), 2 * k ≤ stageOf cfg' rl' ↔ 2 * k ≤ stageOf s rl' := by
      intro rl' k; rw [hst' rl']; by_cases eq : rl' = rl
      · subst eq; simp [hst]; omega
      · simp [eq]
    have htr : cfg'.trace = s.trace := by simp [cfg', Machine.trace, Occurrence.event?]
    have hdel : ∀ r, delCount tma w cfg' r = delCount tma w s r := fun r => by simp [delCount, htr]
    have hinit : ∀ r, initCount cfg' r = initCount s r := fun r => by simp [initCount, htr]
    have hdone : ∀ r e, k11DoneCount cfg' r e = k11DoneCount s r e := fun r e => by
      apply countP_finRange_eq; intro t
      have := heven (.k11 r e t) (if t.val < 2 then 6 else 4)
      by_cases ht : t.val < 2 <;> simp [ht] at this ⊢ <;> simp [this]
    have hframe : ∀ p, p ∉ segWrites rl pc → mem.cell p = s.mem.cell p := by
      intro p hp
      have fs := roleSeg_sound tma rl pc
      rw [hsegEq] at ran
      exact fs.frame s.mem mem ran p (by rw [roleSeg_writes]; exact hp)
    have hframeOther : ∀ p, p.region.name ≠ "scatter" → p.region.name ≠ "rs_per_node" →
        p.region.name ≠ "p2p" → p.region.name ≠ "output" → mem.cell p = s.mem.cell p :=
      fun p h1 h2 h3 h4 => hframe p (seg_not_mem_region rl pc h1 h2 h3 h4)
    -- Helper: lift old witness pair on history append
    have liftH : ∀ {i : Nat} {o : Occurrence}, s.history[i]? = some o → cfg'.history[i]? = some o :=
      fun h => getElem?_append_left_some h
    have hsegExtFlag : ∀ n dst src,
        (Occurrence.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)).extendsRelease
          (.word (NativeWorld.flag n dst src)) := by
      intro n dst src k m hacc hwr
      cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
      rw [hwrites] at hacc; exact absurd hacc (seg_not_mem_flag rl pc n dst src)
    have hsegExtDel : ∀ r,
        (Occurrence.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)).extendsRelease
          (.delivered (WorldBarrier.issuer r)) := fun _ _ he => by simp [Occurrence.event?] at he
    have hclass : ∀ o ∈ cfg'.history, SegClassified cfg' o := by
      intro o mo
      rcases List.mem_append.mp mo with old | last
      · exact segClassified_mono hmono (inv.histClass o old)
      · simp at last; subst o
        exact ⟨rl, pc, rfl, hreads, hwrites, by rw [hst' rl]; simp⟩
    -- Helper for uniqueness of a newly appended segment
    have notInOld : ∀ (r' : Role) (pc' : Nat),
        (segReads r' pc' ≠ ∅ ∨ segWrites r' pc' ≠ ∅) →
        r' = rl → pc' = pc →
        ∀ i : Nat, s.history[i]? ≠ some (.segment (agentOf rl) (segReads rl pc) (segWrites rl pc)) := by
      intro r' pc' hne hr' hpc' i hi
      subst hr'; subst hpc'
      have hc := inv.histClass _ (List.mem_of_getElem? hi)
      rcases hc with ⟨rl₂, pc₂, ha₂, hr₂, hw₂, hle₂⟩
      have heqR : rl₂ = r' := agentOf_injective ha₂.symm
      subst heqR
      have hpcNe : pc₂ ≠ pc' := by omega
      cases rl₂ with
      | main r =>
        rcases pc' with _ | _ | _ | _ <;> rcases pc₂ with _ | _ | _ | _
        all_goals try exact hpcNe rfl
        all_goals try (simp [segReads, segWrites] at hne; done)
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 0) (localRank r) ∈ segWrites (.main r) 0 := Or.inl rfl
          rw [hw₂] at hmem; cases hmem
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 0) (localRank r) ∈ segWrites (.main r) 0 := Or.inl rfl
          rw [hw₂] at hmem; rcases hmem with h1 | h1 <;>
            (have ⟨_, he, _⟩ := scatter_addr_inj h1; cases he)
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 0) (localRank r) ∈ segWrites (.main r) 0 := Or.inl rfl
          rw [hw₂] at hmem; cases hmem
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 1) (localRank r) ∈ segWrites (.main r) 2 := Or.inl rfl
          rw [hw₂] at hmem; rcases hmem with h1 | h1 <;>
            (have ⟨_, he, _⟩ := scatter_addr_inj h1; cases he)
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 1) (localRank r) ∈ segWrites (.main r) 2 := Or.inl rfl
          rw [hw₂] at hmem; cases hmem
        · have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r 1) (localRank r) ∈ segWrites (.main r) 2 := Or.inl rfl
          rw [hw₂] at hmem; cases hmem
      | k11 _ _ _ => simp [segReads, segWrites] at hne
      | proxy _ => simp [segReads, segWrites] at hne
      | issuer r =>
        rcases pc' with _ | _ | _ | _ | _ | _ <;> rcases pc₂ with _ | _ | _ | _ | _ | _
        all_goals try exact hpcNe rfl
        all_goals try (simp [segReads, segWrites] at hne; done)
        all_goals (have hmem : FinalFour.output r ∈ segWrites (.issuer r) 4 := rfl
                   rw [hw₂] at hmem; cases hmem)
      | reduce r =>
        rcases pc' with _ | _ | _ | _ | _ | _ | _ <;> rcases pc₂ with _ | _ | _ | _ | _ | _ | _
        all_goals try exact hpcNe rfl
        all_goals try (simp [segReads, segWrites] at hne; done)
        all_goals
          (try (have hmem : partialSlot r (target r 0) ∈ segWrites (.reduce r) 1 := rfl
                rw [hw₂] at hmem; simp [segWrites, localReduceWrites, localCopyWrites] at hmem
                try (fin_cases r <;> simp [partialSlot, target, node, ownSlot] at hmem))
           try (have hmem : partialSlot r (target r 1) ∈ segWrites (.reduce r) 4 := rfl
                rw [hw₂] at hmem; simp [segWrites, localReduceWrites, localCopyWrites] at hmem
                try (fin_cases r <;> simp [partialSlot, target, node, ownSlot] at hmem))
           try (have hmem : ownSlot r ∈ segWrites (.reduce r) 5 := rfl
                rw [hw₂] at hmem; simp [segWrites, localReduceWrites] at hmem
                try (fin_cases r <;> simp [partialSlot, target, node, ownSlot] at hmem)))
    change Inv tma x w cfg'
    refine {
      lin := lin'
      k11StartVal := fun r e => by
        rw [hframeOther _ (by simp [k11Start]) (by simp [k11Start]) (by simp [k11Start]) (by simp [k11Start]), inv.k11StartVal r e]
        have := heven (.main r) (2 * e.val + 1); simp only [Nat.mul_add] at this ⊢; simp [this]
      k11DoneVal := fun r e => by
        rw [hframeOther _ (by simp [k11Done]) (by simp [k11Done]) (by simp [k11Done]) (by simp [k11Done]), hdone, inv.k11DoneVal r e]
      k12StartVal := fun r => by
        rw [hframeOther _ (by simp [k12Start]) (by simp [k12Start]) (by simp [k12Start]) (by simp [k12Start]), inv.k12StartVal r]
        have := heven (.reduce r) 2; simp [this]
      k12IssuedVal := fun r => by
        rw [hframeOther _ (by simp [k12Issued]) (by simp [k12Issued]) (by simp [k12Issued]) (by simp [k12Issued]), inv.k12IssuedVal r]
        have := heven (.issuer r) 3; simp [this]
      redDoneVal := fun r => by
        rw [hframeOther _ (by simp [redDone]) (by simp [redDone]) (by simp [redDone]) (by simp [redDone]), inv.redDoneVal r]
        have := heven (.reduce r) 6; simp [this]
      markerVal := fun r => by
        rw [hframeOther _ (by simp [FourStream.marker]) (by simp [FourStream.marker]) (by simp [FourStream.marker]) (by simp [FourStream.marker]), inv.markerVal r]
        have := heven (.proxy r) 8; simp [this]
      flagOrder := fun n dst src => by
        have h1 := heven (k11RecvRole n dst src 0) 3
        have h2 := heven (k11SendRole n dst src 0) 2
        have h3 := heven (k11SendRole n dst src 1) 2
        have h4 := heven (k11RecvRole n dst src 1) 3
        have ho := inv.flagOrder n dst src
        exact ⟨fun h => h2.mpr (ho.1 (h1.mp h)), fun h => h1.mpr (ho.2.1 (h3.mp h)), fun h => h3.mpr (ho.2.2 (h4.mp h))⟩
      flagVal := fun n dst src => by
        rw [hframe _ (seg_not_mem_flag rl pc n dst src)]
        have h1 := heven (k11SendRole n dst src 0) 2
        have h2 := heven (k11RecvRole n dst src 0) 3
        have h3 := heven (k11SendRole n dst src 1) 2
        have h4 := heven (k11RecvRole n dst src 1) 3
        simpa only [h1, h2, h3, h4] using inv.flagVal n dst src
      initExact := fun r => by rw [hinit, inv.initExact r]; have := heven (.issuer r) 2; simp [this]
      delBound := fun r => by rw [hdel]; exact inv.delBound r
      delLeInit := fun r h => by rw [hdel] at h; exact le_trans (inv.delLeInit r h) (hmono (.issuer r))
      pendExact := fun r => by rw [hdel]; have := heven (.issuer r) 2; simpa [cfg', this] using inv.pendExact r
      pendInfo := fun o ho => by
        obtain ⟨r, ha', ht', h4, h0, hv⟩ := inv.pendInfo o ho
        exact ⟨r, ha', ht', le_trans h4 (hmono (.issuer r)), by rw [hdel]; exact h0, hv⟩
      pendNodup := inv.pendNodup
      k11StartCausal := fun r e t h => by
        have h1 := heven (.k11 r e t) 1; have h2 := heven (.main r) (2 * e.val + 1)
        exact (by simpa [Nat.mul_add] using h2.mpr (inv.k11StartCausal r e t (h1.mp h)))
      mainDoneCausal := fun r e h t => by
        have hm := heven (.main r) (if e.val = 0 then 2 else 4)
        have h' : (if e.val = 0 then 4 else 8) ≤ stageOf s (.main r) := by
          split_ifs at hm h ⊢ <;> exact hm.mp h
        exact le_trans (inv.mainDoneCausal r e h' t) (hmono _)
      redK11Causal := fun r e h t => by
        have hr := heven (.reduce r) (if e.val = 0 then 1 else 4)
        have h' : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r) := by
          split_ifs at hr h ⊢ <;> exact hr.mp h
        exact le_trans (inv.redK11Causal r e h' t) (hmono _)
      k12StartCausal := fun r h => le_trans (inv.k12StartCausal r ((heven (.issuer r) 1).mp h)) (hmono _)
      k12IssuedCausal := fun r h => le_trans (inv.k12IssuedCausal r ((heven (.reduce r) 3).mp h)) (hmono _)
      redDoneCausal := fun r h => le_trans (inv.redDoneCausal r ((heven (.proxy r) 1).mp h)) (hmono _)
      waitForCausal := fun r q h => by
        rw [hdel]; exact inv.waitForCausal r q ((heven (.proxy r) (q.val + 2)).mp h)
      markerCausal := fun r h => le_trans (inv.markerCausal r ((heven (.issuer r) 4).mp h)) (hmono _)
      inputVal := fun r d => by
        rw [hframeOther _ (by simp [SerialCopy.input]) (by simp [SerialCopy.input]) (by simp [SerialCopy.input]) (by simp [SerialCopy.input])]; exact inv.inputVal r d
      scatterVal := fun r e d h => by
        rw [hst'] at h
        by_cases eq : Role.main r = rl ∧ 2 * e.val = pc
        · obtain ⟨rfl, rfl⟩ := eq
          rw [hsegEq] at ran
          have hmem : mem = SerialCopy.copy e r 1 (SerialCopy.copy e r 0 s.mem) := by
            fin_cases e <;> (simp [roleSeg, scatterRoundSeg] at ran; exact ran.symm)
          change mem.cell _ = _
          rw [hmem]
          have hin0 := inv.inputVal r (rankAt (target r e) 0)
          have hin1 := inv.inputVal r (rankAt (target r e) 1)
          fin_cases r <;> fin_cases e <;> fin_cases d <;>
            simp [SerialCopy.copy, DistState.putCell,
              node, localRank, rankAt, target, SerialCopy.scatter, SerialCopy.input] at hin0 hin1 ⊢ <;>
            first | exact hin0 | exact hin1
        · have hold : 2 * (2 * e.val) + 1 ≤ stageOf s (.main r) := by
            by_cases eqR : Role.main r = rl
            · subst eqR; simp [hst] at h ⊢
              have hne : 2 * e.val ≠ pc := fun h' => eq ⟨rfl, h'⟩
              omega
            · simp [eqR] at h; exact h
          have hnotW : SerialCopy.scatter (rankAt (node r) d) (target r e) (localRank r) ∉ segWrites rl pc := by
            intro hm
            cases rl with
            | main r' =>
              rcases pc with _ | _ | _ | _
              · simp [segWrites, scatterWrites] at hm
                rcases hm with h' | h' <;>
                  (have ⟨hr, he, _⟩ := scatter_addr_inj h'
                   exact eq ⟨congrArg Role.main hr, by simp [he]⟩)
              · cases hm
              · simp [segWrites, scatterWrites] at hm
                rcases hm with h' | h' <;>
                  (have ⟨hr, he, _⟩ := scatter_addr_inj h'
                   exact eq ⟨congrArg Role.main hr, by simp [he]⟩)
              · cases hm
            | k11 _ _ _ => cases hm
            | reduce r' =>
              rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
              all_goals exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [SerialCopy.scatter, partialSlot, ownSlot])
            | issuer r' =>
              rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
              exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [SerialCopy.scatter, FinalFour.output])
            | proxy _ => cases hm
          rw [hframe _ hnotW]; exact inv.scatterVal r e d hold
      rs0Val := fun r h => by
        rw [hst'] at h
        by_cases eq : Role.reduce r = rl ∧ pc = 1
        · obtain ⟨rfl, rfl⟩ := eq
          rw [hsegEq] at ran
          have hpay := localPayload_of_ready inv r 0 (inv.redK11Causal r 0 (by simp [hst]))
          simp [roleSeg, localReduceSeg, hpay] at ran
          change mem.cell _ = _
          rw [← ran, DistState.cell_putCell]
        · have hold : 3 ≤ stageOf s (.reduce r) := by
            by_cases eqR : Role.reduce r = rl
            · subst eqR; simp [hst] at h ⊢; have : pc ≠ 1 := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          have hnotW : partialSlot r (target r 0) ∉ segWrites rl pc := by
            intro hm
            cases rl with
            | main _ => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hm
                        all_goals rcases hm with h' | h' <;> exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [partialSlot, SerialCopy.scatter])
            | k11 _ _ _ => cases hm
            | proxy _ => cases hm
            | issuer _ => rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
                          exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [partialSlot, FinalFour.output])
            | reduce r' =>
              rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
              · have hne : r' ≠ r := fun h' => eq ⟨congrArg Role.reduce h'.symm, rfl⟩
                have hsp := Space.global.inj (congrArg Addr.space hm)
                exact hne (Fin.ext hsp.symm)
              · have hoff := congrArg Addr.offset hm
                have hsp := Space.global.inj (congrArg Addr.space hm)
                have hreq : r = r' := Fin.ext hsp
                subst hreq; fin_cases r <;> simp [partialSlot, target, node] at hoff
              · exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [partialSlot, ownSlot])
          rw [hframe _ hnotW]; exact inv.rs0Val r hold
      rs1Val := fun r h => by
        rw [hst'] at h
        by_cases eq : Role.reduce r = rl ∧ pc = 4
        · obtain ⟨rfl, rfl⟩ := eq
          rw [hsegEq] at ran
          have hpay := localPayload_of_ready inv r 1 (inv.redK11Causal r 1 (by simp [hst]))
          simp [roleSeg, localReduceSeg, hpay] at ran
          change mem.cell _ = _
          rw [← ran, DistState.cell_putCell]
        · have hold : 9 ≤ stageOf s (.reduce r) := by
            by_cases eqR : Role.reduce r = rl
            · subst eqR; simp [hst] at h ⊢; have : pc ≠ 4 := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          have hnotW : partialSlot r (target r 1) ∉ segWrites rl pc := by
            intro hm
            cases rl with
            | main _ => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hm
                        all_goals rcases hm with h' | h' <;> exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [partialSlot, SerialCopy.scatter])
            | k11 _ _ _ => cases hm
            | proxy _ => cases hm
            | issuer _ => rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
                          exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [partialSlot, FinalFour.output])
            | reduce r' =>
              rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
              · have hsp := Space.global.inj (congrArg Addr.space hm)
                have hreq : r = r' := Fin.ext hsp; subst hreq
                have hoff := congrArg Addr.offset hm
                fin_cases r <;> simp [partialSlot, target, node] at hoff
              · have hne : r' ≠ r := fun h' => eq ⟨congrArg Role.reduce h'.symm, rfl⟩
                exact hne (Fin.ext (Space.global.inj (congrArg Addr.space hm)).symm)
              · exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [partialSlot, ownSlot])
          rw [hframe _ hnotW]; exact inv.rs1Val r hold
      ownVal := fun r h => by
        rw [hst'] at h
        by_cases eq : Role.reduce r = rl ∧ pc = 5
        · obtain ⟨rfl, rfl⟩ := eq
          rw [hsegEq] at ran
          simp [roleSeg, localCopySeg] at ran
          change mem.cell _ = _
          rw [← ran, DistState.cell_putCell, ← partial1_eq_node]
          exact inv.rs1Val r (by omega)
        · have hold : 11 ≤ stageOf s (.reduce r) := by
            by_cases eqR : Role.reduce r = rl
            · subst eqR; simp [hst] at h ⊢; have : pc ≠ 5 := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          have hnotW : ownSlot r ∉ segWrites rl pc := by
            intro hm
            cases rl with
            | main _ => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hm
                        all_goals rcases hm with h' | h' <;> exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [ownSlot, SerialCopy.scatter])
            | k11 _ _ _ => cases hm
            | proxy _ => cases hm
            | issuer _ => rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
                          exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [ownSlot, FinalFour.output])
            | reduce r' =>
              rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
              · exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [ownSlot, partialSlot])
              · exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [ownSlot, partialSlot])
              · have hne : r' ≠ r := fun h' => eq ⟨congrArg Role.reduce h'.symm, rfl⟩
                exact hne (Fin.ext (Space.global.inj (congrArg Addr.space hm)).symm)
          rw [hframe _ hnotW]; exact inv.ownVal r hold
      dstVal := fun r h => by
        rw [hdel] at h
        have hnotW : dstOf r ∉ segWrites rl pc := by
          intro hm
          cases rl with
          | main _ => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hm
                      all_goals rcases hm with h' | h' <;> fin_cases r <;> exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [dstOf, SerialCopy.scatter])
          | k11 _ _ _ => cases hm
          | proxy _ => cases hm
          | issuer _ => rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
                        fin_cases r <;> exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [dstOf, FinalFour.output])
          | reduce r' =>
            rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
            · fin_cases r <;> exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [dstOf, partialSlot])
            · fin_cases r <;> exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [dstOf, partialSlot])
            · exact dstOf_ne_ownSlot r r' hm
        rw [hframe _ hnotW]; exact inv.dstVal r h
      outVal := fun r h => by
        rw [hst'] at h
        by_cases eq : Role.issuer r = rl ∧ pc = 4
        · obtain ⟨rfl, rfl⟩ := eq
          rw [hsegEq] at ran
          have hpay := finalPayload_of_ready inv r (by omega)
          simp [roleSeg, FinalFour.segment, hpay] at ran
          change mem.cell _ = _
          rw [← ran, DistState.cell_putCell]
        · have hold : 9 ≤ stageOf s (.issuer r) := by
            by_cases eqR : Role.issuer r = rl
            · subst eqR; simp [hst] at h ⊢; have : pc ≠ 4 := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          have hnotW : FinalFour.output r ∉ segWrites rl pc := by
            intro hm
            cases rl with
            | main _ => rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hm
                        all_goals rcases hm with h' | h' <;> exact absurd (congrArg (fun p : Addr => p.region.name) h') (by simp [FinalFour.output, SerialCopy.scatter])
            | k11 _ _ _ => cases hm
            | proxy _ => cases hm
            | reduce _ =>
              rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hm
              all_goals exact absurd (congrArg (fun p : Addr => p.region.name) hm) (by simp [FinalFour.output, partialSlot, ownSlot])
            | issuer r' =>
              rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hm
              have hne : r' ≠ r := fun h' => eq ⟨congrArg Role.issuer h'.symm, rfl⟩
              exact hne (Fin.ext (Space.global.inj (congrArg Addr.space hm)).symm)
          rw [hframe _ hnotW]; exact inv.outVal r hold
      histClass := hclass
      segRec := fun rl' pc' h => by
        by_cases eq : rl' = rl ∧ pc' = pc
        · obtain ⟨rfl, rfl⟩ := eq
          exact ⟨s.history.length, by simp [cfg', hreads, hwrites]⟩
        · have hold : 2 * pc' + 1 ≤ stageOf s rl' := by
            rw [hst'] at h; by_cases eqR : rl' = rl
            · subst eqR; simp [hst] at h ⊢; have : pc' ≠ pc := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          obtain ⟨i, hi⟩ := inv.segRec rl' pc' hold
          exact ⟨i, liftH hi⟩
      evRec := fun rl' pc' h' t' hg' hle em hmem => by
        obtain ⟨i, hi⟩ := inv.evRec rl' pc' h' t' hg' ((heven rl' (pc' + 1)).mp hle) em hmem
        exact ⟨i, liftH hi⟩
      wMainStart := fun r e h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wMainStart r e (by
          have := heven (.main r) (2 * e.val + 1); simp only [Nat.mul_add] at this ⊢; exact this.mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wK11Start := fun r e t h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wK11Start r e t ((heven _ 1).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wK11Send := fun n dst src e h => by
        obtain ⟨i, j, lt, hi, hj, hwin⟩ := inv.wK11Send n dst src e ((heven _ 2).mp h)
        refine ⟨i, j, lt, liftH hi, liftH hj, fun hn k o hk hko => ?_⟩
        have hn' : ¬ 6 ≤ stageOf s (k11RecvRole n dst src e) := fun h6 => hn (le_trans h6 (hmono _))
        rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
        · exact hwin hn' k o hk hold
        · exact hsegExtFlag n dst src
      wK11Recv := fun n dst src e h => by
        obtain ⟨i, j, lt, hi, hj, hwin⟩ := inv.wK11Recv n dst src e ((heven _ 3).mp h)
        have hjlt : j < s.history.length := (List.getElem?_eq_some_iff.mp hj).1
        refine ⟨i, j, lt, liftH hi, liftH hj, fun k o hik hkj hko => ?_⟩
        rw [List.getElem?_append_left (lt_trans hkj hjlt)] at hko
        exact hwin k o hik hkj hko
      wK11DoneRel := fun n dst src e h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wK11DoneRel n dst src e ((heven _ 6).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wRedK11 := fun r e h => by
        have h' : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r) := by
          have := heven (.reduce r) (if e.val = 0 then 1 else 4)
          split_ifs at this h ⊢ <;> exact this.mp h
        obtain ⟨j, hj, hall⟩ := inv.wRedK11 r e h'
        exact ⟨j, liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, liftH hi⟩⟩
      wRedSeg := fun r e h => by
        by_cases eq : Role.reduce r = rl ∧ (if e.val = 0 then 1 else 4) = pc
        · obtain ⟨rfl, hpcEq⟩ := eq
          have hacq : (if e.val = 0 then 2 else 8) ≤ stageOf s (.reduce r) := by
            split_ifs at hpcEq ⊢ <;> omega
          obtain ⟨i, hi, _⟩ := inv.wRedK11 r e hacq
          have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
          refine ⟨i, s.history.length, hilt, liftH hi, ?_⟩
          have hsegMatch : segReads (.reduce r) pc = localReduceReads r e ∧
              segWrites (.reduce r) pc = localReduceWrites r e := by
            fin_cases e <;> (simp at hpcEq; subst hpcEq; exact ⟨rfl, rfl⟩)
          simp [cfg', hreads, hwrites, hsegMatch.1, hsegMatch.2, agentOf]
        · have hold : (if e.val = 0 then 3 else 9) ≤ stageOf s (.reduce r) := by
            rw [hst'] at h; by_cases eqR : Role.reduce r = rl
            · subst eqR; simp [hst] at h ⊢
              have hne : (if e.val = 0 then 1 else 4) ≠ pc := fun h' => eq ⟨rfl, h'⟩
              fin_cases e <;> simp at hne h ⊢ <;> omega
            · simp [eqR] at h; fin_cases e <;> simpa using h
          obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedSeg r e hold
          exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wK12Rel := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Rel r ((heven (.reduce r) 2).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wK12Acq := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Acq r ((heven (.issuer r) 1).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wK12Init := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Init r ((heven (.issuer r) 2).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wRedDoneRel := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedDoneRel r ((heven (.reduce r) 6).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wRedDoneAcq := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedDoneAcq r ((heven (.proxy r) 1).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wDel := fun r h => by
        rw [hdel] at h
        obtain ⟨i, st, hi, hwin⟩ := inv.wDel r h
        refine ⟨i, st, liftH hi, fun k o hk hko => ?_⟩
        rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
        · exact hwin k o hk hold
        · exact hsegExtDel r
      wWaitPeer := fun r h => by
        obtain ⟨i, j, st, lt, hi, hj⟩ := inv.wWaitPeer r ((heven (.proxy r) ((peer r).val + 2)).mp h)
        exact ⟨i, j, st, lt, liftH hi, liftH hj⟩
      wProxyRel := fun r h => by
        obtain ⟨i₁, i₂, j, lt1, lt2, hi1, hi2, hj⟩ := inv.wProxyRel r ((heven (.proxy r) 8).mp h)
        exact ⟨i₁, i₂, j, lt1, lt2, liftH hi1, liftH hi2, liftH hj⟩
      wMarkerAcq := fun r h => by
        obtain ⟨i, j, lt, hi, hj⟩ := inv.wMarkerAcq r ((heven (.issuer r) 4).mp h)
        exact ⟨i, j, lt, liftH hi, liftH hj⟩
      wFinal := fun r h => by
        by_cases eq : Role.issuer r = rl ∧ pc = 4
        · obtain ⟨rfl, rfl⟩ := eq
          obtain ⟨_, i, _, _, hi⟩ := inv.wMarkerAcq r (by omega)
          have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
          exact ⟨i, s.history.length, hilt, liftH hi, by simp [cfg', hreads, hwrites, segReads, segWrites, agentOf, FinalFour.occurrence, FinalFour.actor, WorldBarrier.issuer]⟩
        · have hold : 9 ≤ stageOf s (.issuer r) := by
            rw [hst'] at h; by_cases eqR : Role.issuer r = rl
            · subst eqR; simp [hst] at h ⊢; have : pc ≠ 4 := fun h' => eq ⟨rfl, h'⟩; omega
            · simp [eqR] at h; exact h
          obtain ⟨i, j, lt, hi, hj⟩ := inv.wFinal r hold
          exact ⟨i, j, lt, liftH hi, liftH hj⟩
      uniqMain := fun r e i j hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqMain r e i j hi0 hj0
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq2
          have hrl : Role.main r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : 2 * e.val = pc := by
            have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r e) (localRank r) ∈ segWrites (.main r) pc := by
              rw [← hwrites, ← hw']; exact Or.inl rfl
            rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hmem
            · fin_cases e <;> try rfl
              rcases hmem with h' | h' <;> (have ⟨_, he, _⟩ := scatter_addr_inj h'; cases he)
            · fin_cases e <;> try rfl
              rcases hmem with h' | h' <;> (have ⟨_, he, _⟩ := scatter_addr_inj h'; cases he)
          have hne : segReads (.main r) pc ≠ ∅ ∨ segWrites (.main r) pc ≠ ∅ :=
            Or.inr (fun h => by
              have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r e) (localRank r) ∈ (∅ : Set Addr) := by
                rw [← h]; fin_cases e <;> (simp at hpcEq; subst hpcEq; exact Or.inl rfl)
              exact hmem)
          exact absurd (by fin_cases e <;> (simp at hpcEq; subst hpcEq; exact hi0)) (notInOld (.main r) pc hne rfl rfl i)
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq1
          have hrl : Role.main r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : 2 * e.val = pc := by
            have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r e) (localRank r) ∈ segWrites (.main r) pc := by
              rw [← hwrites, ← hw']; exact Or.inl rfl
            rcases pc with _ | _ | _ | _ <;> simp [segWrites, scatterWrites] at hmem
            · fin_cases e <;> try rfl
              rcases hmem with h' | h' <;> (have ⟨_, he, _⟩ := scatter_addr_inj h'; cases he)
            · fin_cases e <;> try rfl
              rcases hmem with h' | h' <;> (have ⟨_, he, _⟩ := scatter_addr_inj h'; cases he)
          have hne : segReads (.main r) pc ≠ ∅ ∨ segWrites (.main r) pc ≠ ∅ :=
            Or.inr (fun h => by
              have hmem : SerialCopy.scatter (rankAt (node r) 0) (target r e) (localRank r) ∈ (∅ : Set Addr) := by
                rw [← h]; fin_cases e <;> (simp at hpcEq; subst hpcEq; exact Or.inl rfl)
              exact hmem)
          exact absurd (by fin_cases e <;> (simp at hpcEq; subst hpcEq; exact hj0)) (notInOld (.main r) pc hne rfl rfl j)
        · rfl
      uniqRed := fun r e i j hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqRed r e i j hi0 hj0
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq2
          have hrl : Role.reduce r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : (if e.val = 0 then 1 else 4) = pc := by
            have hmem : partialSlot r (target r e) ∈ segWrites (.reduce r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hmem
            · fin_cases e <;> try rfl
              fin_cases r <;> simp [partialSlot, target, node] at hmem
            · fin_cases e <;> try rfl
              fin_cases r <;> simp [partialSlot, target, node] at hmem
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [partialSlot, ownSlot])
          have hne : segReads (.reduce r) pc ≠ ∅ ∨ segWrites (.reduce r) pc ≠ ∅ :=
            Or.inr (fun h => by
              have hmem : partialSlot r (target r e) ∈ (∅ : Set Addr) := by
                rw [← h]; fin_cases e <;> (simp at hpcEq; subst hpcEq; rfl)
              exact hmem)
          exact absurd (by fin_cases e <;> (simp at hpcEq; subst hpcEq; exact hi0)) (notInOld (.reduce r) pc hne rfl rfl i)
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq1
          have hrl : Role.reduce r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : (if e.val = 0 then 1 else 4) = pc := by
            have hmem : partialSlot r (target r e) ∈ segWrites (.reduce r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hmem
            · fin_cases e <;> try rfl
              fin_cases r <;> simp [partialSlot, target, node] at hmem
            · fin_cases e <;> try rfl
              fin_cases r <;> simp [partialSlot, target, node] at hmem
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [partialSlot, ownSlot])
          have hne : segReads (.reduce r) pc ≠ ∅ ∨ segWrites (.reduce r) pc ≠ ∅ :=
            Or.inr (fun h => by
              have hmem : partialSlot r (target r e) ∈ (∅ : Set Addr) := by
                rw [← h]; fin_cases e <;> (simp at hpcEq; subst hpcEq; rfl)
              exact hmem)
          exact absurd (by fin_cases e <;> (simp at hpcEq; subst hpcEq; exact hj0)) (notInOld (.reduce r) pc hne rfl rfl j)
        · rfl
      uniqCopy := fun r i j hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqCopy r i j hi0 hj0
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq2
          have hrl : Role.reduce r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : pc = 5 := by
            have hmem : ownSlot r ∈ segWrites (.reduce r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hmem
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [ownSlot, partialSlot])
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [ownSlot, partialSlot])
            · rfl
          subst hpcEq
          have hne : segReads (.reduce r) 5 ≠ ∅ ∨ segWrites (.reduce r) 5 ≠ ∅ :=
            Or.inr (fun h => by have hmem : ownSlot r ∈ (∅ : Set Addr) := by rw [← h]; rfl
                                exact hmem)
          exact absurd hi0 (notInOld (.reduce r) 5 hne rfl rfl i)
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq1
          have hrl : Role.reduce r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : pc = 5 := by
            have hmem : ownSlot r ∈ segWrites (.reduce r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ | _ <;> simp [segWrites, localReduceWrites, localCopyWrites] at hmem
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [ownSlot, partialSlot])
            · exact absurd (congrArg (fun p : Addr => p.region.name) hmem) (by simp [ownSlot, partialSlot])
            · rfl
          subst hpcEq
          have hne : segReads (.reduce r) 5 ≠ ∅ ∨ segWrites (.reduce r) 5 ≠ ∅ :=
            Or.inr (fun h => by have hmem : ownSlot r ∈ (∅ : Set Addr) := by rw [← h]; rfl
                                exact hmem)
          exact absurd hj0 (notInOld (.reduce r) 5 hne rfl rfl j)
        · rfl
      uniqInit := fun r i j hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, heq1⟩
        · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, heq2⟩
          · exact inv.uniqInit r i j hi0 hj0
          · cases heq2
        · cases heq1
      uniqDel := fun r i j s₁ s₂ hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, heq1⟩
        · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, heq2⟩
          · exact inv.uniqDel r i j s₁ s₂ hi0 hj0
          · cases heq2
        · cases heq1
      uniqFinal := fun r i j hi hj => by
        rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, heq1⟩ <;>
        rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, heq2⟩
        · exact inv.uniqFinal r i j hi0 hj0
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq2
          have hrl : Role.issuer r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : pc = 4 := by
            have hmem : FinalFour.output r ∈ segWrites (.issuer r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hmem
            rfl
          subst hpcEq
          have hne : segReads (.issuer r) 4 ≠ ∅ ∨ segWrites (.issuer r) 4 ≠ ∅ :=
            Or.inr (fun h => by have hmem : FinalFour.output r ∈ (∅ : Set Addr) := by rw [← h]; rfl
                                exact hmem)
          exact absurd hi0 (notInOld (.issuer r) 4 hne rfl rfl i)
        · obtain ⟨ha', _, hw'⟩ := Occurrence.segment.inj heq1
          have hrl : Role.issuer r = rl := agentOf_injective ha'
          subst hrl
          have hpcEq : pc = 4 := by
            have hmem : FinalFour.output r ∈ segWrites (.issuer r) pc := by
              rw [← hwrites, ← hw']; rfl
            rcases pc with _ | _ | _ | _ | _ | _ <;> simp [segWrites, FinalFour.writes] at hmem
            rfl
          subst hpcEq
          have hne : segReads (.issuer r) 4 ≠ ∅ ∨ segWrites (.issuer r) 4 ≠ ∅ :=
            Or.inr (fun h => by have hmem : FinalFour.output r ∈ (∅ : Set Addr) := by rw [← h]; rfl
                                exact hmem)
          exact absurd hj0 (notInOld (.issuer r) 4 hne rfl rfl j)
        · rfl
    }

/-! ### Preservation under `step.deliver` -/

open private linear_step from bench.dist.tutorials.T06.Proofs.FullHost in
theorem inv_step_deliver {tma : Bool} {x : Inputs} {w : CellWrites} {s : Config Nat}
    (inv : Inv tma x w s) {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (launch tma w).initialCount b.counter = some old)
    (ordered : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o)
    (disj : ∀ p, b.counter = .word p → p ∉ o.transfer.dst)
    (acc : (Event.complete o.transfer).AccessibleBy (launch tma w).symm o.owner)
    (free : ∀ k p m, (k, p, m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ pre ++ post, p ∉ other.transfer.dst) :
    Inv tma x w (Config.mk
      ⟨deliverMemory (launch tma w).cells s.toMachine o b old,
       s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ s.pc) := by
  have lin' := linear_step inv.lin (step.deliver outstanding bound counter ordered disj acc free)
  obtain ⟨r, ho, htr, h4, hdel0, hvals⟩ := inv.pendInfo o (by rw [outstanding]; simp)
  have hbEq : b = ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
    rw [htr] at bound
    exact Option.some.inj (bound.symm.trans (transfer_completion r))
  have hmemEq : deliverMemory (launch tma w).cells s.toMachine o b old =
      w.put s.mem (dstOf r) (bf16Payload (expected x r 0)) := by
    simp [deliverMemory, bumpMem, hbEq, hvals, htr, transfer_dst, launch]
  let cfg' : Config Nat := Config.mk
    ⟨deliverMemory (launch tma w).cells s.toMachine o b old,
     s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ s.pc
  have hst' : stageOf cfg' = stageOf s := rfl
  have htrace' : cfg'.trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [cfg', Machine.trace, Occurrence.event?]
  have hdel' : ∀ q : Fin 4, delCount tma w cfg' q = if q = r then 1 else delCount tma w s q := by
    intro q
    simp only [delCount, htrace', counter_value_snoc, Event.bump?, bound]
    by_cases hq : q = r
    · subst hq
      have h0 : Counter.value (launch tma w).initialCount s.trace (.delivered (WorldBarrier.issuer q)) = 0 := hdel0
      simp [hbEq, SignalOp.apply, h0]
    · have hne : Counter.delivered (WorldBarrier.issuer r) ≠ Counter.delivered (WorldBarrier.issuer q) := by
        intro eq; exact hq (Fin.ext (congrArg Agent.rankOf (Counter.delivered.inj eq)).symm)
      simp [hq, hbEq, hne]
  have hinit' : ∀ q : Fin 4, initCount cfg' q = initCount s q := by
    intro q; simp [initCount, htrace', List.countP_append]
  have hcell : ∀ p : Addr, cfg'.mem.cell p =
      if p = dstOf r then bf16Payload (expected x r 0) else s.mem.cell p := by
    intro p; simp only [cfg', hmemEq]
    by_cases hp : p = dstOf r
    · subst hp; simp [w.read_same]
    · simp [hp, w.read_other _ _ _ _ hp]
  have hcellNe : ∀ p : Addr, p ≠ dstOf r → cfg'.mem.cell p = s.mem.cell p := by
    intro p hp; rw [hcell p, if_neg hp]
  have hcellReg : ∀ p : Addr, p.region.name ≠ "p2p" → cfg'.mem.cell p = s.mem.cell p := by
    intro p hp; apply hcellNe p; intro eq; subst eq; fin_cases r <;> exact hp rfl
  have liftH : ∀ {i : Nat} {oc : Occurrence}, s.history[i]? = some oc → cfg'.history[i]? = some oc :=
    fun h => getElem?_append_left_some h
  have hdelExtFlag : ∀ n dst src,
      (Occurrence.delivered o.owner o.transfer o.start).extendsRelease (.word (NativeWorld.flag n dst src)) := by
    intro n dst src k m hacc _
    rw [htr] at hacc
    simp [Occurrence.access, Event.accesses, transfer_dst, transfer_nbi, transfer_completion, Bump.accesses] at hacc
    obtain ⟨_, heq, _⟩ := hacc
    fin_cases r <;> exact absurd (congrArg (fun p : Addr => p.region.name) heq) (by simp [NativeWorld.flag, NativeSite.word, dstOf])
  have hnoOldDel : ∀ (i s₁ : Nat), s.history[i]? ≠ some (.delivered (WorldBarrier.issuer r) (transfer r) s₁) := by
    intro i s₁ hi
    have hmem : (WorldBarrier.issuer r, Event.complete (transfer r)) ∈ s.trace :=
      List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, rfl⟩
    have hpos : 0 < s.trace.countP (fun ae => decide (ae.2 = .complete (transfer r))) :=
      List.countP_pos_iff.mpr ⟨_, hmem, decide_eq_true rfl⟩
    rw [inv.delCount_eq_countP r, hdel0] at hpos; omega
  have hnotInRest : ∀ o' ∈ pre ++ post, o'.transfer ≠ transfer r := by
    intro o' ho' heq
    have ho's : o' ∈ s.pending := by rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
    have hos : o ∈ s.pending := by rw [outstanding]; simp
    have hEq := inv.pendNodup o' ho's o hos (heq.trans htr.symm)
    rw [hEq] at ho'
    have hacc0 : (AccessKind.store, dstOf r, Mode.plain) ∈ (Event.complete o.transfer).accesses := by
      rw [htr]; simp [Event.accesses, transfer_dst]
    have hnotin := free .store (dstOf r) .plain hacc0 o ho'
    exact hnotin (by rw [htr, transfer_dst]; simp)
  change Inv tma x w cfg'
  refine {
    lin := lin'
    k11StartVal := fun q e => by rw [hcellReg _ (by simp [k11Start]), hst']; exact inv.k11StartVal q e
    k11DoneVal := fun q e => by rw [hcellReg _ (by simp [k11Done])]; exact inv.k11DoneVal q e
    k12StartVal := fun q => by rw [hcellReg _ (by simp [k12Start]), hst']; exact inv.k12StartVal q
    k12IssuedVal := fun q => by rw [hcellReg _ (by simp [k12Issued]), hst']; exact inv.k12IssuedVal q
    redDoneVal := fun q => by rw [hcellReg _ (by simp [redDone]), hst']; exact inv.redDoneVal q
    markerVal := fun q => by rw [hcellReg _ (by simp [FourStream.marker]), hst']; exact inv.markerVal q
    flagOrder := inv.flagOrder
    flagVal := fun n dst src => by rw [hcellReg _ (by simp [NativeWorld.flag, NativeSite.word]), hst']; exact inv.flagVal n dst src
    initExact := fun q => by rw [hinit', hst']; exact inv.initExact q
    delBound := fun q => by rw [hdel']; split_ifs <;> [omega; exact inv.delBound q]
    delLeInit := fun q h => by
      rw [hdel'] at h; split_ifs at h with hq
      · subst hq; exact h4
      · exact inv.delLeInit q h
    pendExact := fun q => by
      rw [hdel', hst']
      by_cases hq : q = r
      · subst hq; simp only [if_true, one_ne_zero, and_false, iff_false, not_exists, not_and]
        exact fun o' ho' => hnotInRest o' ho'
      · simp only [hq, if_false]
        constructor
        · rintro ⟨o', ho', htr'⟩
          exact (inv.pendExact q).mp ⟨o', by rw [outstanding]; simp only [cfg', List.mem_append, List.mem_cons] at ho' ⊢; tauto, htr'⟩
        · intro hcond
          obtain ⟨o', ho', htr_o'⟩ := (inv.pendExact q).mpr hcond
          rw [outstanding] at ho'
          rcases List.mem_append.mp ho' with hpre | htail
          · exact ⟨o', List.mem_append_left _ hpre, htr_o'⟩
          · rcases List.mem_cons.mp htail with rfl | hpost
            · exact absurd (transfer_inj (htr_o'.symm.trans htr)) hq
            · exact ⟨o', List.mem_append_right _ hpost, htr_o'⟩
    pendInfo := fun o' ho' => by
      have ho's : o' ∈ s.pending := by rw [outstanding]; simp only [cfg', List.mem_append, List.mem_cons] at ho' ⊢; tauto
      obtain ⟨q, ha', ht', h4', h0', hv'⟩ := inv.pendInfo o' ho's
      have hne : q ≠ r := fun eq => hnotInRest o' ho' (eq ▸ ht')
      exact ⟨q, ha', ht', h4', by rw [hdel', if_neg hne]; exact h0', hv'⟩
    pendNodup := fun o₁ h1 o₂ h2 eq =>
      inv.pendNodup o₁ (by rw [outstanding]; simp only [cfg', List.mem_append, List.mem_cons] at h1 ⊢; tauto)
        o₂ (by rw [outstanding]; simp only [cfg', List.mem_append, List.mem_cons] at h2 ⊢; tauto) eq
    k11StartCausal := inv.k11StartCausal
    mainDoneCausal := inv.mainDoneCausal
    redK11Causal := inv.redK11Causal
    k12StartCausal := inv.k12StartCausal
    k12IssuedCausal := inv.k12IssuedCausal
    redDoneCausal := inv.redDoneCausal
    waitForCausal := fun q₁ q₂ h => by
      rw [hdel']; split_ifs with hq
      · rfl
      · exact inv.waitForCausal q₁ q₂ h
    markerCausal := inv.markerCausal
    inputVal := fun q d => by rw [hcellReg _ (by simp [SerialCopy.input])]; exact inv.inputVal q d
    scatterVal := fun q e d h => by rw [hcellReg _ (by simp [SerialCopy.scatter])]; exact inv.scatterVal q e d h
    rs0Val := fun q h => by rw [hcellReg _ (by simp [partialSlot])]; exact inv.rs0Val q h
    rs1Val := fun q h => by rw [hcellReg _ (by simp [partialSlot])]; exact inv.rs1Val q h
    ownVal := fun q h => by rw [hcellNe _ (Ne.symm (dstOf_ne_ownSlot r q))]; exact inv.ownVal q h
    dstVal := fun q h => by
      rw [hdel'] at h
      by_cases hq : q = r
      · subst hq; rw [hcell, if_pos rfl]
      · simp only [hq, if_false] at h
        rw [hcellNe _ (fun eq => hq (dstOf_inj eq))]; exact inv.dstVal q h
    outVal := fun q h => by rw [hcellReg _ (by simp [FinalFour.output])]; exact inv.outVal q h
    histClass := fun oc moc => by
      rcases List.mem_append.mp moc with old | last
      · exact inv.histClass oc old
      · simp at last; subst oc; exact ⟨r, ho, htr, h4⟩
    segRec := fun rl pc h => by obtain ⟨i, hi⟩ := inv.segRec rl pc h; exact ⟨i, liftH hi⟩
    evRec := fun rl pc h' t' hg hle em hmem => by
      obtain ⟨i, hi⟩ := inv.evRec rl pc h' t' hg hle em hmem; exact ⟨i, liftH hi⟩
    wMainStart := fun q e h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wMainStart q e h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wK11Start := fun q e t h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wK11Start q e t h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wK11Send := fun n dst src e h => by
      obtain ⟨i, j, lt, hi, hj, hwin⟩ := inv.wK11Send n dst src e h
      refine ⟨i, j, lt, liftH hi, liftH hj, fun hn k oc hk hko => ?_⟩
      rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
      · exact hwin hn k oc hk hold
      · exact hdelExtFlag n dst src
    wK11Recv := fun n dst src e h => by
      obtain ⟨i, j, lt, hi, hj, hwin⟩ := inv.wK11Recv n dst src e h
      have hjlt : j < s.history.length := (List.getElem?_eq_some_iff.mp hj).1
      refine ⟨i, j, lt, liftH hi, liftH hj, fun k oc hik hkj hko => ?_⟩
      rw [List.getElem?_append_left (lt_trans hkj hjlt)] at hko
      exact hwin k oc hik hkj hko
    wK11DoneRel := fun n dst src e h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wK11DoneRel n dst src e h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wRedK11 := fun q e h => by
      obtain ⟨j, hj, hall⟩ := inv.wRedK11 q e h
      exact ⟨j, liftH hj, fun src => by obtain ⟨i, lt, hi⟩ := hall src; exact ⟨i, lt, liftH hi⟩⟩
    wRedSeg := fun q e h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedSeg q e h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wK12Rel := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Rel q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wK12Acq := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Acq q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wK12Init := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wK12Init q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wRedDoneRel := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedDoneRel q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wRedDoneAcq := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wRedDoneAcq q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wDel := fun q h => by
      rw [hdel'] at h
      by_cases hq : q = r
      · subst hq
        refine ⟨s.history.length, o.start, by simp [cfg', ho, htr], fun k oc hk hko => ?_⟩
        have hlt := (List.getElem?_eq_some_iff.mp hko).1
        simp [cfg'] at hlt; omega
      · simp only [hq, if_false] at h
        obtain ⟨i, st, hi, hwin⟩ := inv.wDel q h
        refine ⟨i, st, liftH hi, fun k oc hk hko => ?_⟩
        rcases getElem?_snoc_cases hko with ⟨_, hold⟩ | ⟨_, rfl⟩
        · exact hwin k oc hk hold
        · intro e he b' hb' hbc
          simp [Occurrence.event?] at he; subst he
          simp [Event.bump?, bound] at hb'; subst hb'
          rw [hbEq] at hbc
          exact absurd (Fin.ext (congrArg Agent.rankOf (Counter.delivered.inj hbc)).symm) hq
    wWaitPeer := fun q h => by obtain ⟨i, j, st, lt, hi, hj⟩ := inv.wWaitPeer q h; exact ⟨i, j, st, lt, liftH hi, liftH hj⟩
    wProxyRel := fun q h => by obtain ⟨i₁, i₂, j, l1, l2, h1, h2, hj⟩ := inv.wProxyRel q h; exact ⟨i₁, i₂, j, l1, l2, liftH h1, liftH h2, liftH hj⟩
    wMarkerAcq := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wMarkerAcq q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    wFinal := fun q h => by obtain ⟨i, j, lt, hi, hj⟩ := inv.wFinal q h; exact ⟨i, j, lt, liftH hi, liftH hj⟩
    uniqMain := fun q e i j hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact inv.uniqMain q e i j hi0 hj0
        · cases h2
      · cases h1
    uniqRed := fun q e i j hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact inv.uniqRed q e i j hi0 hj0
        · cases h2
      · cases h1
    uniqCopy := fun q i j hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact inv.uniqCopy q i j hi0 hj0
        · cases h2
      · cases h1
    uniqInit := fun q i j hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact inv.uniqInit q i j hi0 hj0
        · cases h2
      · cases h1
    uniqDel := fun q i j s₁ s₂ hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨rfl, h1⟩ <;>
      rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨rfl, h2⟩
      · exact inv.uniqDel q i j s₁ s₂ hi0 hj0
      · have ht' := (Occurrence.delivered.inj h2).2.1
        have hqr : q = r := transfer_inj (ht'.trans htr); subst hqr
        exact absurd hi0 (hnoOldDel i s₁)
      · have ht' := (Occurrence.delivered.inj h1).2.1
        have hqr : q = r := transfer_inj (ht'.trans htr); subst hqr
        exact absurd hj0 (hnoOldDel j s₂)
      · rfl
    uniqFinal := fun q i j hi hj => by
      rcases getElem?_snoc_cases hi with ⟨_, hi0⟩ | ⟨_, h1⟩
      · rcases getElem?_snoc_cases hj with ⟨_, hj0⟩ | ⟨_, h2⟩
        · exact inv.uniqFinal q i j hi0 hj0
        · cases h2
      · cases h1
  }

end VeriTile.Bench.T06.FullHost
