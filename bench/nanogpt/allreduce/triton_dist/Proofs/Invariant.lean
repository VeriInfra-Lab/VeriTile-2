import bench.nanogpt.allreduce.triton_dist.Proofs.Launch

/-!
# Reachable State Invariant for Repaired One-Shot & One-Shot TMA AllReduce (K-N.23, #220)

Establishes the exact inductive invariant `Inv G nbi w init s` for every reachable
configuration `s` of `launch G nbi w` from an arbitrary initial state `init : DistState`,
with **zero `open private`**.

Each active CTA `(r, pid)` advances monotonically through linear stages `0 .. maxStage G pid`,
with `s.pc (agent G r pid) = cursorAt G nbi r pid (st r pid)`. Each transfer `(src, dst)`
is initiated at most once and delivered at most once. The invariant tracks:
- exact cursor positions and inactive-agent `none` cursors;
- exact pending-transfer shape, uniqueness, and captured/source values;
- exact memory contents for `inputAddr`, `symmSigAddr`, `symmBufAddr`, and `outputAddr`;
- exact history classification and occurrence ordering (for `RosterDiscipline` and `DRF`).
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

noncomputable section

/-! ## Peer Position Helper -/

/-- Position of `peer` inside `putPeers G (peerOwner G peer)`. -/
def peerPos (G : Geom) (peer : Fin G.W) : Nat :=
  (putPeers G (peerOwner G peer)).idxOf peer

theorem peerPos_lt (G : Geom) (peer : Fin G.W) :
    peerPos G peer < (putPeers G (peerOwner G peer)).length :=
  List.idxOf_lt_length_of_mem (peer_mem_putPeers_owner G peer)

theorem putPeers_getElem_peerPos (G : Geom) (peer : Fin G.W) :
    (putPeers G (peerOwner G peer))[peerPos G peer]'(peerPos_lt G peer) = peer :=
  List.getElem_idxOf (peerPos_lt G peer)

theorem peerPos_putPeers_getElem {G : Geom} {pid : Fin G.numCtas} {k : Nat}
    (hk : k < (putPeers G pid).length) :
    let peer := (putPeers G pid)[k]'hk
    peerOwner G peer = pid ∧ peerPos G peer = k := by
  have hown := putPeers_getElem_owner hk
  refine ⟨hown, ?_⟩
  have h1 := putPeers_getElem_peerPos G ((putPeers G pid)[k]'hk)
  have hlt := peerPos_lt G ((putPeers G pid)[k]'hk)
  simp only [hown] at h1 hlt
  exact putPeers_getElem_inj hlt hk h1

/-! ## Linear Stage Representation -/

def maxStage (G : Geom) (pid : Fin G.numCtas) : Nat :=
  17 + 2 * (putPeers G pid).length + 2 * G.W

def initStage (G : Geom) (pid : Fin G.numCtas) : Nat :=
  if pid = cta0 G then 0 else 4

def putDoneStage (G : Geom) (dst : Fin G.W) : Nat :=
  10 + 2 * peerPos G dst

def waitDoneStage (G : Geom) (pid : Fin G.numCtas) (src : Fin G.W) : Nat :=
  14 + 2 * (putPeers G pid).length + 2 * src.val

theorem putDoneStage_le_preWait (G : Geom) (dst : Fin G.W) :
    putDoneStage G dst ≤ 8 + 2 * (putPeers G (peerOwner G dst)).length := by
  have h := peerPos_lt G dst
  unfold putDoneStage
  omega

theorem waitDoneStage_le_postWait (G : Geom) (pid : Fin G.numCtas) (src : Fin G.W) :
    waitDoneStage G pid src ≤ 12 + 2 * (putPeers G pid).length + 2 * G.W := by
  have h := src.isLt
  unfold waitDoneStage
  omega

/-- Exact `Option (Cursor (PC G))` of CTA `(r, pid)` at linear stage `st`. -/
def cursorAt (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) (st : Nat) :
    Option (Cursor (PC G)) :=
  let P := (putPeers G pid).length
  let W := G.W
  if st = 0 then some (.ready .resetSig)
  else if st = 1 then some (.waiting (barAllArriveEv G r) [] (fun _ => .barAllWait))
  else if st = 2 then some (.ready .barAllWait)
  else if st = 3 then some (.waiting (barAllWaitEv G r) [] (fun _ => .gridArrive))
  else if st = 4 then some (.ready .gridArrive)
  else if st = 5 then some (.waiting (gridArriveEv G r pid) [] (fun _ => .gridWait))
  else if st = 6 then some (.ready .gridWait)
  else if st = 7 then some (.waiting (gridWaitEv G r pid) [] (fun _ => nextPutPC G pid 0))
  else if hput : 8 ≤ st ∧ st < 8 + 2 * P then
    let k := (st - 8) / 2
    have hk : k < P := by omega
    if (st - 8) % 2 = 0 then some (.ready (.put k))
    else some (.waiting (putEv G nbi r pid ((putPeers G pid)[k]'hk)) [] (fun _ => nextPutPC G pid (k + 1)))
  else if st = 8 + 2 * P then some (.ready .preWaitSyncArrive)
  else if st = 9 + 2 * P then some (.waiting (preWaitArriveEv G r pid) [] (fun _ => .preWaitSyncWait))
  else if st = 10 + 2 * P then some (.ready .preWaitSyncWait)
  else if st = 11 + 2 * P then some (.waiting (preWaitWaitEv G r pid) [] (fun _ => nextWaitPC G 0))
  else if hwait : 12 + 2 * P ≤ st ∧ st < 12 + 2 * P + 2 * W then
    let k := (st - (12 + 2 * P)) / 2
    have hk : k < W := by omega
    if (st - (12 + 2 * P)) % 2 = 0 then some (.ready (.waitSig k))
    else some (.waiting (waitSigEv G r pid ⟨k, hk⟩) [] (fun _ => nextWaitPC G (k + 1)))
  else if st = 12 + 2 * P + 2 * W then some (.ready .postWaitSyncArrive)
  else if st = 13 + 2 * P + 2 * W then some (.waiting (postWaitArriveEv G r pid) [] (fun _ => .postWaitSyncWait))
  else if st = 14 + 2 * P + 2 * W then some (.ready .postWaitSyncWait)
  else if st = 15 + 2 * P + 2 * W then some (.waiting (postWaitWaitEv G r pid) [] (fun _ => .reduce))
  else if st = 16 + 2 * P + 2 * W then some (.ready .reduce)
  else none

theorem cursorAt_init (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) :
    cursorAt G nbi r pid (initStage G pid) =
      some (.ready (if pid = cta0 G then .resetSig else .gridArrive)) := by
  unfold initStage
  by_cases h : pid = cta0 G <;> simp [h, cursorAt]

theorem cursorAt_maxStage (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) :
    cursorAt G nbi r pid (maxStage G pid) = none := by
  have hW := G.hW
  unfold maxStage cursorAt; dsimp only
  repeat first | rw [dif_neg (by omega)] | rw [if_neg (by omega)]

theorem cursorAt_isSome_of_lt {G : Geom} {nbi : Bool} {r : Fin G.W} {pid : Fin G.numCtas} {st : Nat}
    (hlt : st < maxStage G pid) : (cursorAt G nbi r pid st).isSome = true := by
  have hW := G.hW
  unfold maxStage at hlt
  unfold cursorAt; dsimp only
  by_cases h0 : st = 0; · simp [h0]
  rw [if_neg h0]; by_cases h1 : st = 1; · simp [h1]
  rw [if_neg h1]; by_cases h2 : st = 2; · simp [h2]
  rw [if_neg h2]; by_cases h3 : st = 3; · simp [h3]
  rw [if_neg h3]; by_cases h4 : st = 4; · simp [h4]
  rw [if_neg h4]; by_cases h5 : st = 5; · simp [h5]
  rw [if_neg h5]; by_cases h6 : st = 6; · simp [h6]
  rw [if_neg h6]; by_cases h7 : st = 7; · simp [h7]
  rw [if_neg h7]; by_cases hp : 8 ≤ st ∧ st < 8 + 2 * (putPeers G pid).length
  · rw [dif_pos hp]; split <;> rfl
  rw [dif_neg hp]; by_cases h8 : st = 8 + 2 * (putPeers G pid).length; · simp [h8]
  rw [if_neg h8]; by_cases h9 : st = 9 + 2 * (putPeers G pid).length; · simp [h9]
  rw [if_neg h9]; by_cases h10 : st = 10 + 2 * (putPeers G pid).length; · simp [h10]
  rw [if_neg h10]; by_cases h11 : st = 11 + 2 * (putPeers G pid).length; · simp [h11]
  rw [if_neg h11]; by_cases hw : 12 + 2 * (putPeers G pid).length ≤ st ∧ st < 12 + 2 * (putPeers G pid).length + 2 * G.W
  · rw [dif_pos hw]; split <;> rfl
  rw [dif_neg hw]; by_cases h12 : st = 12 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h12]
  rw [if_neg h12]; by_cases h13 : st = 13 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h13]
  rw [if_neg h13]; by_cases h14 : st = 14 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h14]
  rw [if_neg h14]; by_cases h15 : st = 15 + 2 * (putPeers G pid).length + 2 * G.W; · simp [h15]
  rw [if_neg h15]; rw [if_pos (by omega)]; rfl

theorem cursorAt_nextPut (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) (k : Nat)
    (hk : k ≤ (putPeers G pid).length) :
    cursorAt G nbi r pid (8 + 2 * k) = some (.ready (nextPutPC G pid k)) := by
  have hW := G.hW
  unfold nextPutPC
  by_cases hlt : k < (putPeers G pid).length
  · rw [if_pos hlt]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_pos (by omega), if_pos (by omega)]
    congr 3; omega
  · rw [if_neg hlt]
    have heq : k = (putPeers G pid).length := by omega
    subst heq
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_pos rfl]

theorem cursorAt_nextWait (G : Geom) (nbi : Bool) (r : Fin G.W) (pid : Fin G.numCtas) (k : Nat)
    (hk : k ≤ G.W) :
    cursorAt G nbi r pid (12 + 2 * (putPeers G pid).length + 2 * k) = some (.ready (nextWaitPC G k)) := by
  have hW := G.hW
  unfold nextWaitPC
  by_cases hlt : k < G.W
  · rw [if_pos hlt]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_pos (by omega), if_pos (by omega)]
    congr 3; omega
  · rw [if_neg hlt]
    have heq : k = G.W := by omega
    subst heq
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_neg (by omega), if_pos rfl]

/-! ## History Occurrence Classification & Ordering Helpers -/

theorem getElem?_snoc_lt {α : Type} {l : List α} {x : α} {i : Nat} (hi : i < l.length) :
    (l ++ [x])[i]? = l[i]? := by
  rw [List.getElem?_append_left hi]

theorem getElem?_snoc_eq {α : Type} {l : List α} {x : α} :
    (l ++ [x])[l.length]? = some x := by
  simp

theorem lt_length_of_getElem?_eq_some {α : Type} {l : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : i < l.length := by
  by_contra hge
  rw [List.getElem?_eq_none (by omega)] at h
  cases h

theorem snoc_lift {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : l[i]? = some y) : (l ++ [x])[i]? = some y :=
  (List.getElem?_append_left (lt_length_of_getElem?_eq_some h)).trans h

theorem snoc_eq_some_iff {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ x = y) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt] at h; exact Or.inl ⟨hlt, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp only [getElem?_snoc_eq, Option.some.injEq] at h; exact Or.inr ⟨rfl, h⟩
    · have hge : (l ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none hge] at h; cases h

theorem snoc_eq_some_of_ne {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) (hne : x ≠ y) : i < l.length ∧ l[i]? = some y := by
  rcases snoc_eq_some_iff h with h1 | ⟨_, rfl⟩
  · exact h1
  · exact (hne rfl).elim

theorem countP_snoc {α : Type} (p : α → Bool) (l : List α) (x : α) :
    (l ++ [x]).countP p = l.countP p + if p x then 1 else 0 := by
  simp [List.countP_append]

theorem filterMap_snoc {α β : Type} (f : α → Option β) (l : List α) (x : α) :
    (l ++ [x]).filterMap f = l.filterMap f ++ match f x with | some y => [y] | none => [] := by
  cases hx : f x <;> simp [List.filterMap_append, hx]

theorem counter_value_snoc (init : Counter → Nat) (tr : Trace) (ae : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [ae]) c =
      match ae.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
                  else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases ae.2.bump? <;> rfl

/-- Exact memory write fold lemma: writing disjoint cells in a list preserves other cells. -/
theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (s : DistState) (q : Addr)
    (haway : ∀ pv ∈ xs, q ≠ pv.1) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) s).cell q = s.cell q := by
  induction xs generalizing s with
  | nil => rfl
  | cons pv rest ih =>
    dsimp only [List.foldl]
    rw [ih _ (fun x hx => haway x (List.mem_cons_of_mem _ hx))]
    exact w.read_other s pv.1 q pv.2 (haway pv List.mem_cons_self)

theorem foldl_put_hit (w : CellWrites) (xs : List (Addr × MemCell)) (s : DistState)
    (q : Addr) (v : MemCell)
    (hagree : ∀ pv ∈ xs, pv.1 = q → pv.2 = v)
    (hhit : (∃ pv ∈ xs, pv.1 = q) ∨ s.cell q = v) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) s).cell q = v := by
  induction xs generalizing s with
  | nil => simpa using hhit
  | cons pv rest ih =>
    dsimp only [List.foldl]
    apply ih _ (fun x hx => hagree x (List.mem_cons_of_mem _ hx))
    by_cases heq : pv.1 = q
    · right; rw [heq, w.read_same]; exact hagree pv List.mem_cons_self heq
    · rw [w.read_other _ _ _ _ (Ne.symm heq)]
      rcases hhit with ⟨x, hx, hxq⟩ | hs
      · rcases List.mem_cons.mp hx with rfl | hx'
        · exact absurd hxq heq
        · exact Or.inl ⟨x, hx', hxq⟩
      · exact Or.inr hs

theorem zip_map_eq {α β γ : Type} (xs : List α) (f : α → β) (g : α → γ) :
    (xs.map f).zip (xs.map g) = xs.map (fun x => (f x, g x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

/-- Exact cell reads after delivering `putTransfer G nbi src dst`.
Written with the expanded body of `deliverMemory` so zero `open private` is needed! -/
theorem deliver_putTransfer_cells (G : Geom) (nbi : Bool) (w : CellWrites) (s : Machine)
    (src dst : Fin G.W) (start old : Nat)
    (vals : Option (List MemCell))
    (hvals : (vals = if nbi then none else some ((List.finRange G.nElems).map (fun e => s.mem.cell (inputAddr G src e)))) ∨
             ∃ init : DistState, vals = some ((List.finRange G.nElems).map (fun e => init.cell (inputAddr G src e))) ∧
               ∀ e, init.cell (inputAddr G src e) = s.mem.cell (inputAddr G src e)) :
    let o : Outstanding := ⟨agent G src (peerOwner G dst), putTransfer G nbi src dst, start, vals⟩
    let b : Bump := ⟨.word (symmSigAddr G dst src), .set, 1, .shmem .release⟩
    let data := o.values.getD (o.transfer.src.map s.mem.cell)
    let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) s.mem
    let mem' := w.put copied (symmSigAddr G dst src) (.of .nat (b.op.apply old b.amount))
    (mem'.cell (symmSigAddr G dst src) = .of .nat 1) ∧
    (∀ e : Fin G.nElems, mem'.cell (symmBufAddr G dst src e) = s.mem.cell (inputAddr G src e)) ∧
    (∀ q : Addr, q ≠ symmSigAddr G dst src → (∀ e : Fin G.nElems, q ≠ symmBufAddr G dst src e) →
      mem'.cell q = s.mem.cell q) := by
  intro o b data copied mem'
  have hdata : data = (List.finRange G.nElems).map (fun e => s.mem.cell (inputAddr G src e)) := by
    simp only [data, o, putTransfer, List.map_map, Function.comp_def]
    rcases hvals with rfl | ⟨init, rfl, hagree⟩
    · cases nbi <;> rfl
    · simp only [Option.getD_some]
      exact List.map_congr_left (fun e _ => hagree e)
  have hzip : o.transfer.dst.zip data =
      (List.finRange G.nElems).map (fun e => (symmBufAddr G dst src e, s.mem.cell (inputAddr G src e))) := by
    rw [hdata]
    exact zip_map_eq _ _ _
  refine ⟨?_, ?_, ?_⟩
  · simp [mem', b, SignalOp.apply, w.read_same]
  · intro e
    rw [show mem'.cell (symmBufAddr G dst src e) = copied.cell (symmBufAddr G dst src e) from
      w.read_other _ _ _ _ (symmBufAddr_ne_symmSigAddr dst src dst src e)]
    dsimp only [copied]
    rw [hzip]
    refine foldl_put_hit w _ s.mem (symmBufAddr G dst src e) (s.mem.cell (inputAddr G src e)) ?_ ?_
    · intro pv hpv heq
      obtain ⟨e', _, rfl⟩ := List.mem_map.mp hpv
      obtain ⟨_, _, hee⟩ := symmBufAddr_inj heq
      rw [hee]
    · exact Or.inl ⟨(symmBufAddr G dst src e, s.mem.cell (inputAddr G src e)),
        List.mem_map.mpr ⟨e, List.mem_finRange e, rfl⟩, rfl⟩
  · intro q hqsig hqbuf
    rw [show mem'.cell q = copied.cell q from w.read_other _ _ _ _ hqsig]
    dsimp only [copied]
    rw [hzip]
    refine foldl_put_other w _ s.mem q ?_
    intro pv hpv
    obtain ⟨e', _, rfl⟩ := List.mem_map.mp hpv
    exact hqbuf e'

/-! ## Inductive Reachable Invariant -/

/-- Exact occurrence shape predicate for `launch G nbi w`: every occurrence in a reachable
history belongs to one of the launch's defined steps. -/
def ValidOcc (G : Geom) (nbi : Bool) (oc : Occurrence) : Prop :=
  (∃ r : Fin G.W, oc = .segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .segment (agent G r pid) ∅ ∅) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas,
    oc = .segment (agent G r pid) (reduceReadSet G r pid) {p | isOwnedOutCell G r pid p = true}) ∨
  (∃ r : Fin G.W, oc = .issued (agent G r (cta0 G)) (barAllArriveEv G r)) ∨
  (∃ r : Fin G.W, oc = .issued (agent G r (cta0 G)) (barAllWaitEv G r)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (gridArriveEv G r pid)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (gridWaitEv G r pid)) ∨
  (∃ src dst : Fin G.W, oc = .issued (agent G src (peerOwner G dst)) (putEv G nbi src (peerOwner G dst) dst)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (preWaitArriveEv G r pid)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (preWaitWaitEv G r pid)) ∨
  (∃ r src : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (waitSigEv G r pid src)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (postWaitArriveEv G r pid)) ∨
  (∃ r : Fin G.W, ∃ pid : Fin G.numCtas, oc = .issued (agent G r pid) (postWaitWaitEv G r pid)) ∨
  (∃ src dst : Fin G.W, ∃ start : Nat,
    oc = .delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) start)

/-- Complete inductive invariant of reachable configurations of `launch G nbi w`,
indexed by the ghost stage function `st` and delivery table `deliv`. -/
structure ARInvAt (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState)
    (s : Config (PC G)) (st : Fin G.W → Fin G.numCtas → Nat) (deliv : Fin G.W → Fin G.W → Bool) : Prop where
  stBounds : ∀ r pid, initStage G pid ≤ st r pid ∧ st r pid ≤ maxStage G pid
  pcActive : ∀ r pid, s.pc (agent G r pid) = cursorAt G nbi r pid (st r pid)
  pcInactive : ∀ a, who? G a = none → s.pc a = none
  delivImpliesInit : ∀ src dst, deliv src dst = true → putDoneStage G dst ≤ st src (peerOwner G dst)
  /-- Pending transfers correspond 1-to-1 with initiated-but-not-delivered `(src, dst)` pairs. -/
  pendShape : ∀ o ∈ s.pending, ∃ src dst : Fin G.W,
    o.owner = agent G src (peerOwner G dst) ∧
    o.transfer = putTransfer G nbi src dst ∧
    putDoneStage G dst ≤ st src (peerOwner G dst) ∧
    deliv src dst = false ∧
    s.history[o.start]? = some (.issued (agent G src (peerOwner G dst))
      (putEv G nbi src (peerOwner G dst) dst)) ∧
    o.values = if nbi then none
      else some ((List.finRange G.nElems).map (fun e => init.cell (inputAddr G src e)))
  pendCount : ∀ src dst : Fin G.W,
    s.pending.countP (fun o => decide (o.transfer = putTransfer G nbi src dst)) =
      if putDoneStage G dst ≤ st src (peerOwner G dst) ∧ deliv src dst = false then 1 else 0
  /-- Barrier monotonicity across ranks and CTAs. -/
  barAllMono : ∀ r : Fin G.W, 4 ≤ st r (cta0 G) → ∀ q : Fin G.W, 2 ≤ st q (cta0 G)
  gridBarMono : ∀ r : Fin G.W, ∀ pid : Fin G.numCtas, 8 ≤ st r pid →
    ∀ p' : Fin G.numCtas, 6 ≤ st r p'
  waitSigMono : ∀ dst src : Fin G.W, ∀ pid : Fin G.numCtas,
    waitDoneStage G pid src ≤ st dst pid → deliv src dst = true
  /-- Exact abstract counter values. -/
  barAllVal : Counter.value (launch G nbi w).initialCount s.trace barAllCounter =
    (List.finRange G.W).countP (fun r => decide (2 ≤ st r (cta0 G)))
  gridBarVal : ∀ r : Fin G.W, Counter.value (launch G nbi w).initialCount s.trace (gridBarCounter r) =
    (List.finRange G.numCtas).countP (fun pid => decide (6 ≤ st r pid))
  preWaitVal : ∀ r : Fin G.W, ∀ pid : Fin G.numCtas,
    Counter.value (launch G nbi w).initialCount s.trace (preWaitPhaseCounter G r pid) =
      if 10 + 2 * (putPeers G pid).length ≤ st r pid then 1 else 0
  postWaitVal : ∀ r : Fin G.W, ∀ pid : Fin G.numCtas,
    Counter.value (launch G nbi w).initialCount s.trace (postWaitPhaseCounter G r pid) =
      if 14 + 2 * (putPeers G pid).length + 2 * G.W ≤ st r pid then 1 else 0
  /-- Exact memory contents. -/
  inputMem : ∀ r e, s.mem.cell (inputAddr G r e) = init.cell (inputAddr G r e)
  symmSigMem : ∀ dst src,
    s.mem.cell (symmSigAddr G dst src) =
      if deliv src dst = true then .of .nat 1
      else if 1 ≤ st dst (cta0 G) then .of .nat 0
      else init.cell (symmSigAddr G dst src)
  symmBufMem : ∀ dst src e,
    s.mem.cell (symmBufAddr G dst src e) =
      if deliv src dst = true then init.cell (inputAddr G src e)
      else init.cell (symmBufAddr G dst src e)
  outputMem : ∀ r e,
    s.mem.cell (outputAddr G r e) =
      if st r (G.ownerCta e) = maxStage G (G.ownerCta e) then
        MemCell.real ((ringOrder G.W r).eval (fun src => cellReal (init.cell (inputAddr G src e))))
      else init.cell (outputAddr G r e)
  /-- History occurrence shape & exact positions for `RosterDiscipline` and `DRF`. -/
  validHist : ∀ (i : Nat) (oc : Occurrence), s.history[i]? = some oc → ValidOcc G nbi oc
  resetPos : ∀ r : Fin G.W,
    (1 ≤ st r (cta0 G) → ∃ i : Nat, s.history[i]? = some (.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true})) ∧
    (∀ i : Nat, s.history[i]? = some (.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) → 1 ≤ st r (cta0 G))
  resetUnique : ∀ r (i j : Nat),
    s.history[i]? = some (.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) →
    s.history[j]? = some (.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) → i = j
  barAllArrPos : ∀ r : Fin G.W,
    (2 ≤ st r (cta0 G) → ∃ i : Nat, s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllArriveEv G r))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllArriveEv G r)) → 2 ≤ st r (cta0 G))
  barAllArrUnique : ∀ r (i j : Nat),
    s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllArriveEv G r)) →
    s.history[j]? = some (.issued (agent G r (cta0 G)) (barAllArriveEv G r)) → i = j
  barAllWaitPos : ∀ r : Fin G.W,
    (4 ≤ st r (cta0 G) → ∃ i : Nat, s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r)) → 4 ≤ st r (cta0 G))
  barAllWaitUnique : ∀ r (i j : Nat),
    s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r)) →
    s.history[j]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r)) → i = j
  gridArrPos : ∀ r pid,
    (6 ≤ st r pid → ∃ i : Nat, s.history[i]? = some (.issued (agent G r pid) (gridArriveEv G r pid))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r pid) (gridArriveEv G r pid)) → 6 ≤ st r pid)
  gridArrUnique : ∀ r pid (i j : Nat),
    s.history[i]? = some (.issued (agent G r pid) (gridArriveEv G r pid)) →
    s.history[j]? = some (.issued (agent G r pid) (gridArriveEv G r pid)) → i = j
  gridWaitPos : ∀ r pid,
    (8 ≤ st r pid → ∃ i : Nat, s.history[i]? = some (.issued (agent G r pid) (gridWaitEv G r pid))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r pid) (gridWaitEv G r pid)) → 8 ≤ st r pid)
  gridWaitUnique : ∀ r pid (i j : Nat),
    s.history[i]? = some (.issued (agent G r pid) (gridWaitEv G r pid)) →
    s.history[j]? = some (.issued (agent G r pid) (gridWaitEv G r pid)) → i = j
  putPos : ∀ src dst,
    (putDoneStage G dst ≤ st src (peerOwner G dst) →
      ∃ i : Nat, s.history[i]? = some (.issued (agent G src (peerOwner G dst))
        (putEv G nbi src (peerOwner G dst) dst))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G src (peerOwner G dst))
        (putEv G nbi src (peerOwner G dst) dst)) →
      putDoneStage G dst ≤ st src (peerOwner G dst))
  putUnique : ∀ src dst (i j : Nat),
    s.history[i]? = some (.issued (agent G src (peerOwner G dst))
      (putEv G nbi src (peerOwner G dst) dst)) →
    s.history[j]? = some (.issued (agent G src (peerOwner G dst))
      (putEv G nbi src (peerOwner G dst) dst)) → i = j
  delivPos : ∀ src dst,
    (deliv src dst = true →
      ∃ (i start : Nat), start < i ∧
        s.history[start]? = some (.issued (agent G src (peerOwner G dst))
          (putEv G nbi src (peerOwner G dst) dst)) ∧
        s.history[i]? = some (.delivered (agent G src (peerOwner G dst))
          (putTransfer G nbi src dst) start)) ∧
    (∀ (i start : Nat), s.history[i]? = some (.delivered (agent G src (peerOwner G dst))
        (putTransfer G nbi src dst) start) →
      deliv src dst = true ∧ start < i ∧
        s.history[start]? = some (.issued (agent G src (peerOwner G dst))
          (putEv G nbi src (peerOwner G dst) dst)))
  delivUnique : ∀ src dst (i j s₁ s₂ : Nat),
    s.history[i]? = some (.delivered (agent G src (peerOwner G dst))
      (putTransfer G nbi src dst) s₁) →
    s.history[j]? = some (.delivered (agent G src (peerOwner G dst))
      (putTransfer G nbi src dst) s₂) → i = j
  waitSigPos : ∀ dst pid src,
    (waitDoneStage G pid src ≤ st dst pid →
      ∃ i : Nat, s.history[i]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src)) →
      waitDoneStage G pid src ≤ st dst pid)
  reducePos : ∀ r pid, (∃ e : Fin G.nElems, G.ownerCta e = pid) →
    (st r pid = maxStage G pid →
      ∃ i : Nat, s.history[i]? = some (.segment (agent G r pid) (reduceReadSet G r pid)
        {p | isOwnedOutCell G r pid p = true})) ∧
    (∀ i : Nat, s.history[i]? = some (.segment (agent G r pid) (reduceReadSet G r pid)
        {p | isOwnedOutCell G r pid p = true}) → st r pid = maxStage G pid)
  reduceUnique : ∀ r pid (i j : Nat), (∃ e : Fin G.nElems, G.ownerCta e = pid) →
    s.history[i]? = some (.segment (agent G r pid) (reduceReadSet G r pid)
      {p | isOwnedOutCell G r pid p = true}) →
    s.history[j]? = some (.segment (agent G r pid) (reduceReadSet G r pid)
      {p | isOwnedOutCell G r pid p = true}) → i = j
  /-- Exact inter-event temporal orderings in `s.history`. -/
  ordResetBarArr : ∀ r (i j : Nat),
    s.history[i]? = some (.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) →
    s.history[j]? = some (.issued (agent G r (cta0 G)) (barAllArriveEv G r)) → i < j
  ordBarArrBarWait : ∀ r q (i j : Nat),
    s.history[i]? = some (.issued (agent G q (cta0 G)) (barAllArriveEv G q)) →
    s.history[j]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r)) → i < j
  ordBarWaitGridArr : ∀ r (i j : Nat),
    s.history[i]? = some (.issued (agent G r (cta0 G)) (barAllWaitEv G r)) →
    s.history[j]? = some (.issued (agent G r (cta0 G)) (gridArriveEv G r (cta0 G))) → i < j
  ordGridArrGridWait : ∀ r p₁ p₂ (i j : Nat),
    s.history[i]? = some (.issued (agent G r p₁) (gridArriveEv G r p₁)) →
    s.history[j]? = some (.issued (agent G r p₂) (gridWaitEv G r p₂)) → i < j
  ordGridWaitPut : ∀ src dst (i j : Nat),
    s.history[i]? = some (.issued (agent G src (peerOwner G dst)) (gridWaitEv G src (peerOwner G dst))) →
    s.history[j]? = some (.issued (agent G src (peerOwner G dst)) (putEv G nbi src (peerOwner G dst) dst)) →
    i < j
  ordGridWaitWaitSig : ∀ dst pid src (i j : Nat),
    s.history[i]? = some (.issued (agent G dst pid) (gridWaitEv G dst pid)) →
    s.history[j]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src)) → i < j
  ordDelivWaitSig : ∀ dst pid src (i j start : Nat),
    s.history[i]? = some (.delivered (agent G src (peerOwner G dst)) (putTransfer G nbi src dst) start) →
    s.history[j]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src)) → i < j
  ordWaitSigReduce : ∀ dst pid src (i j : Nat), (∃ e : Fin G.nElems, G.ownerCta e = pid) →
    s.history[i]? = some (.issued (agent G dst pid) (waitSigEv G dst pid src)) →
    s.history[j]? = some (.segment (agent G dst pid) (reduceReadSet G dst pid)
      {p | isOwnedOutCell G dst pid p = true}) → i < j
  /-- Pre/post CTA phase barrier positions (for `RosterDiscipline`). -/
  preWaitArrPos : ∀ r pid,
    (10 + 2 * (putPeers G pid).length ≤ st r pid →
      ∃ i : Nat, s.history[i]? = some (.issued (agent G r pid) (preWaitArriveEv G r pid))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r pid) (preWaitArriveEv G r pid)) →
      10 + 2 * (putPeers G pid).length ≤ st r pid)
  preWaitArrUnique : ∀ r pid (i j : Nat),
    s.history[i]? = some (.issued (agent G r pid) (preWaitArriveEv G r pid)) →
    s.history[j]? = some (.issued (agent G r pid) (preWaitArriveEv G r pid)) → i = j
  postWaitArrPos : ∀ r pid,
    (14 + 2 * (putPeers G pid).length + 2 * G.W ≤ st r pid →
      ∃ i : Nat, s.history[i]? = some (.issued (agent G r pid) (postWaitArriveEv G r pid))) ∧
    (∀ i : Nat, s.history[i]? = some (.issued (agent G r pid) (postWaitArriveEv G r pid)) →
      14 + 2 * (putPeers G pid).length + 2 * G.W ≤ st r pid)
  postWaitArrUnique : ∀ r pid (i j : Nat),
    s.history[i]? = some (.issued (agent G r pid) (postWaitArriveEv G r pid)) →
    s.history[j]? = some (.issued (agent G r pid) (postWaitArriveEv G r pid)) → i = j
  /-- M2 `RosterDiscipline` holds on `s.trace`. -/
  rosterDisc : RosterDiscipline (launch G nbi w) s.trace

def ARInv (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) (s : Config (PC G)) : Prop :=
  ∃ st deliv, ARInvAt G nbi w init s st deliv

/-! ## Helper: `Transfer.pending` and `InFlight` from `ARInvAt` -/

theorem inv_inFlight_iff {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv) :
    ∀ src dst : Fin G.W,
      (putTransfer G nbi src dst).pending s.trace =
        if putDoneStage G dst ≤ st src (peerOwner G dst) ∧ deliv src dst = false then 1 else 0 := by
  intro src dst
  have hinit : s.trace.countP (fun x => decide (x.2 = .initiate (putTransfer G nbi src dst))) =
      if putDoneStage G dst ≤ st src (peerOwner G dst) then 1 else 0 := by
    by_cases hdone : putDoneStage G dst ≤ st src (peerOwner G dst)
    · rw [if_pos hdone]
      obtain ⟨i, hi⟩ := (inv.putPos src dst).1 hdone
      have hlen := lt_length_of_getElem?_eq_some hi
      have hcnt : ∀ (l : List Occurrence),
          (l.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate (putTransfer G nbi src dst))) =
            l.countP (fun oc => decide (oc.event?.map Prod.snd = some (.initiate (putTransfer G nbi src dst)))) := by
        intro l; induction l with
        | nil => rfl
        | cons x xs ih =>
          cases hx : x.event? with
          | none => simp [hx, ih]
          | some ae =>
            simp only [List.filterMap_cons, hx, List.countP_cons, Option.map_some, Option.some.injEq, ih]
      rw [Machine.trace, hcnt]
      have hpred : ∀ (k : Nat) (oc : Occurrence), s.history[k]? = some oc →
          (oc.event?.map Prod.snd = some (.initiate (putTransfer G nbi src dst)) ↔ k = i) := by
        intro k oc hk
        constructor
        · intro hev
          rcases inv.validHist k oc hk with
            ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
            ⟨s', d', rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
          all_goals simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
            putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
          obtain ⟨rfl, rfl⟩ := putTransfer_inj hev
          exact inv.putUnique s' d' k i hk hi
        · rintro rfl
          rw [hi] at hk; cases hk
          simp [Occurrence.event?, putEv]
      have hcount_one : ∀ (l : List Occurrence) (p : Occurrence → Bool) (idx : Nat),
          idx < l.length →
          (∀ k oc, l[k]? = some oc → (p oc = true ↔ k = idx)) →
          l.countP p = 1 := by
        intro l p idx
        induction l generalizing idx with
        | nil => intro hlt; simp at hlt
        | cons x xs ih =>
          intro hlt hiff
          cases idx with
          | zero =>
            have hx : p x = true := (hiff 0 x rfl).mpr rfl
            have hrest : xs.countP p = 0 := List.countP_eq_zero.mpr fun y hy => by
              obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hy
              intro hp
              have := (hiff (k + 1) xs[k] (by simp [hk])).mp hp
              omega
            simp [hx, hrest]
          | succ idx' =>
            have hx : p x = false := Bool.eq_false_iff.mpr fun hp => by
              have := (hiff 0 x rfl).mp hp; omega
            have hrest := ih idx' (by simpa using hlt) (fun k oc hk => by
              simpa using hiff (k + 1) oc (by simpa using hk))
            simp [hx, hrest]
      exact hcount_one s.history _ i hlen (fun k oc hk => by
        simpa [decide_eq_true_eq] using hpred k oc hk)
    · rw [if_neg hdone]
      apply List.countP_eq_zero.mpr
      intro ae hae heq
      simp only [decide_eq_true_eq] at heq
      obtain ⟨oc, hoc, hev⟩ := List.mem_filterMap.mp hae
      obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
      have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
      rcases inv.validHist k _ hk' with
        ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
        ⟨s', d', he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
      all_goals rw [he] at hev; simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
      all_goals subst hev; simp at heq
      obtain ⟨rfl, rfl⟩ := putTransfer_inj heq
      exact hdone ((inv.putPos s' d').2 k (by rw [hk', he]))
  have hcomp : s.trace.countP (fun x => decide (x.2 = .complete (putTransfer G nbi src dst))) =
      if deliv src dst = true then 1 else 0 := by
    by_cases hdel : deliv src dst = true
    · rw [if_pos hdel]
      obtain ⟨i, start, _, _, hi⟩ := (inv.delivPos src dst).1 hdel
      have hlen := lt_length_of_getElem?_eq_some hi
      have hcnt : ∀ (l : List Occurrence),
          (l.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .complete (putTransfer G nbi src dst))) =
            l.countP (fun oc => decide (oc.event?.map Prod.snd = some (.complete (putTransfer G nbi src dst)))) := by
        intro l; induction l with
        | nil => rfl
        | cons x xs ih =>
          cases hx : x.event? with
          | none => simp [hx, ih]
          | some ae =>
            simp only [List.filterMap_cons, hx, List.countP_cons, Option.map_some, Option.some.injEq, ih]
      rw [Machine.trace, hcnt]
      have hpred : ∀ (k : Nat) (oc : Occurrence), s.history[k]? = some oc →
          (oc.event?.map Prod.snd = some (.complete (putTransfer G nbi src dst)) ↔ k = i) := by
        intro k oc hk
        constructor
        · intro hev
          rcases inv.validHist k oc hk with
            ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
            ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨s', d', st', rfl⟩
          all_goals simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
            putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
          obtain ⟨rfl, rfl⟩ := putTransfer_inj hev
          exact inv.delivUnique s' d' k i st' start hk hi
        · rintro rfl
          rw [hi] at hk; cases hk
          simp [Occurrence.event?]
      have hcount_one : ∀ (l : List Occurrence) (p : Occurrence → Bool) (idx : Nat),
          idx < l.length →
          (∀ k oc, l[k]? = some oc → (p oc = true ↔ k = idx)) →
          l.countP p = 1 := by
        intro l p idx
        induction l generalizing idx with
        | nil => intro hlt; simp at hlt
        | cons x xs ih =>
          intro hlt hiff
          cases idx with
          | zero =>
            have hx : p x = true := (hiff 0 x rfl).mpr rfl
            have hrest : xs.countP p = 0 := List.countP_eq_zero.mpr fun y hy => by
              obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hy
              intro hp
              have := (hiff (k + 1) xs[k] (by simp [hk])).mp hp
              omega
            simp [hx, hrest]
          | succ idx' =>
            have hx : p x = false := Bool.eq_false_iff.mpr fun hp => by
              have := (hiff 0 x rfl).mp hp; omega
            have hrest := ih idx' (by simpa using hlt) (fun k oc hk => by
              simpa using hiff (k + 1) oc (by simpa using hk))
            simp [hx, hrest]
      exact hcount_one s.history _ i hlen (fun k oc hk => by
        simpa [decide_eq_true_eq] using hpred k oc hk)
    · rw [if_neg hdel]
      apply List.countP_eq_zero.mpr
      intro ae hae heq
      simp only [decide_eq_true_eq] at heq
      obtain ⟨oc, hoc, hev⟩ := List.mem_filterMap.mp hae
      obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
      have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
      rcases inv.validHist k _ hk' with
        ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
        ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨s', d', st', he⟩
      all_goals rw [he] at hev; simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
      all_goals subst hev; simp at heq
      obtain ⟨rfl, rfl⟩ := putTransfer_inj heq
      exact hdel ((inv.delivPos s' d').2 k st' (by rw [hk', he])).1
  have hdi := inv.delivImpliesInit src dst
  unfold Transfer.pending
  rw [hinit, hcomp]
  by_cases hd : deliv src dst = true
  · simp [hd, hdi hd]
  · have hfd : deliv src dst = false := Bool.eq_false_iff.mpr hd
    by_cases hi : putDoneStage G dst ≤ st src (peerOwner G dst) <;> simp [hfd, hi]

theorem inv_not_inFlight_nonBuf {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv) {p : Addr}
    (hnon : ∀ dst src e, p ≠ symmBufAddr G dst src e) : ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, hdst⟩
  unfold Transfer.pending at hpos
  have h1 : 0 < s.trace.countP (fun x => decide (x.2 = .initiate t)) := by omega
  obtain ⟨ae, hae, heq⟩ := List.countP_pos_iff.mp h1
  simp only [decide_eq_true_eq] at heq
  obtain ⟨oc, hoc, hev⟩ := List.mem_filterMap.mp hae
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
  have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
  rcases inv.validHist k _ hk' with
    ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
    ⟨src, dst, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
  all_goals rw [he] at hev; simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
    putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
  all_goals subst hev; simp at heq
  subst heq
  obtain ⟨e, rfl⟩ := mem_putTransfer_dst_iff.mp hdst
  exact hnon dst src e rfl

theorem inv_not_inFlight_symmBuf_of_deliv {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv) {dst src : Fin G.W} {e : Fin G.nElems}
    (hdel : deliv src dst = true) : ¬ InFlight s.trace (symmBufAddr G dst src e) := by
  rintro ⟨t, hpos, hdst⟩
  have h1 : 0 < s.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, hae, heq⟩ := List.countP_pos_iff.mp h1
  simp only [decide_eq_true_eq] at heq
  obtain ⟨oc, hoc, hev⟩ := List.mem_filterMap.mp hae
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
  have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
  rcases inv.validHist k _ hk' with
    ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
    ⟨s', d', he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
  all_goals rw [he] at hev; simp [Occurrence.event?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
    putEv, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv] at hev
  all_goals subst hev; simp at heq
  subst heq
  obtain ⟨e', heq'⟩ := mem_putTransfer_dst_iff.mp hdst
  obtain ⟨rfl, rfl, _⟩ := symmBufAddr_inj heq'
  rw [inv_inFlight_iff inv src dst, hdel] at hpos
  simp at hpos

/-! ## Base Case: `inv_initial` -/

theorem invAt_initial (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    ARInvAt G nbi w init ((launch G nbi w).initial init)
      (fun _ pid => initStage G pid) (fun _ _ => false) where
  stBounds r pid := by
    refine ⟨le_refl _, ?_⟩
    unfold initStage maxStage
    split <;> omega
  pcActive r pid := by
    simp [Launch.initial, launch_start_agent, cursorAt_init]
  pcInactive a h := by
    simp [Launch.initial, launch_start_none h]
  delivImpliesInit _ _ h := by cases h
  pendShape _ h := by simp [Launch.initial] at h
  pendCount src dst := by
    have : ¬ putDoneStage G dst ≤ initStage G (peerOwner G dst) := by
      unfold putDoneStage initStage; split <;> omega
    simp [Launch.initial, this]
  barAllMono r h := by simp [initStage] at h
  gridBarMono r pid h := by unfold initStage at h; split at h <;> omega
  waitSigMono dst src pid h := by unfold waitDoneStage initStage at h; split at h <;> omega
  barAllVal := by
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, launch, barAllCounter, initStage]
  gridBarVal r := by
    have h0 : (List.finRange G.numCtas).countP (fun pid => decide (6 ≤ initStage G pid)) = 0 :=
      List.countP_eq_zero.mpr (fun pid _ => by unfold initStage; split <;> simp)
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, launch, gridBarCounter, h0]
  preWaitVal r pid := by
    have : ¬ 10 + 2 * (putPeers G pid).length ≤ initStage G pid := by
      unfold initStage; split <;> omega
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, launch, preWaitPhaseCounter, this]
  postWaitVal r pid := by
    have : ¬ 14 + 2 * (putPeers G pid).length + 2 * G.W ≤ initStage G pid := by
      unfold initStage; split <;> omega
    simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, launch, postWaitPhaseCounter, this]
  inputMem _ _ := rfl
  symmSigMem dst _ := by simp [Launch.initial, initStage]
  symmBufMem _ _ _ := by simp [Launch.initial]
  outputMem r e := by
    have : initStage G (G.ownerCta e) ≠ maxStage G (G.ownerCta e) := by
      unfold initStage maxStage; split <;> omega
    simp [Launch.initial, this]
  validHist _ _ h := by simp [Launch.initial] at h
  resetPos r := ⟨fun h => by simp [initStage] at h, fun _ h => by simp [Launch.initial] at h⟩
  resetUnique _ _ _ h := by simp [Launch.initial] at h
  barAllArrPos r := ⟨fun h => by simp [initStage] at h, fun _ h => by simp [Launch.initial] at h⟩
  barAllArrUnique _ _ _ h := by simp [Launch.initial] at h
  barAllWaitPos r := ⟨fun h => by simp [initStage] at h, fun _ h => by simp [Launch.initial] at h⟩
  barAllWaitUnique _ _ _ h := by simp [Launch.initial] at h
  gridArrPos r pid := ⟨fun h => by unfold initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  gridArrUnique _ _ _ _ h := by simp [Launch.initial] at h
  gridWaitPos r pid := ⟨fun h => by unfold initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  gridWaitUnique _ _ _ _ h := by simp [Launch.initial] at h
  putPos src dst := ⟨fun h => by unfold putDoneStage initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  putUnique _ _ _ _ h := by simp [Launch.initial] at h
  delivPos _ _ := ⟨(fun h => by cases h), (fun _ _ h => by simp [Launch.initial] at h)⟩
  delivUnique _ _ _ _ _ _ h := by simp [Launch.initial] at h
  waitSigPos _ pid src := ⟨fun h => by unfold waitDoneStage initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  reducePos _ pid _ := ⟨fun h => by unfold initStage maxStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  reduceUnique _ _ _ _ _ h := by simp [Launch.initial] at h
  ordResetBarArr _ _ _ h := by simp [Launch.initial] at h
  ordBarArrBarWait _ _ _ _ h := by simp [Launch.initial] at h
  ordBarWaitGridArr _ _ _ h := by simp [Launch.initial] at h
  ordGridArrGridWait _ _ _ _ _ h := by simp [Launch.initial] at h
  ordGridWaitPut _ _ _ _ h := by simp [Launch.initial] at h
  ordGridWaitWaitSig _ _ _ _ _ h := by simp [Launch.initial] at h
  ordDelivWaitSig _ _ _ _ _ _ h := by simp [Launch.initial] at h
  ordWaitSigReduce _ _ _ _ _ _ h := by simp [Launch.initial] at h
  preWaitArrPos _ pid := ⟨fun h => by unfold initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  preWaitArrUnique _ _ _ _ h := by simp [Launch.initial] at h
  postWaitArrPos _ pid := ⟨fun h => by unfold initStage at h; split at h <;> omega,
    fun _ h => by simp [Launch.initial] at h⟩
  postWaitArrUnique _ _ _ _ h := by simp [Launch.initial] at h
  rosterDisc pre x post h := by simp [Launch.initial, Machine.trace] at h

theorem inv_initial (G : Geom) (nbi : Bool) (w : CellWrites) (init : DistState) :
    ARInv G nbi w init ((launch G nbi w).initial init) :=
  ⟨_, _, invAt_initial G nbi w init⟩

/-! ## RosterDiscipline Preservation Helper -/

private theorem list_eq_snoc_of_ne_nil {α : Type} {l : List α} (h : l ≠ []) :
    ∃ init last, l = init ++ [last] :=
  ⟨l.dropLast, l.getLast h, (List.dropLast_append_getLast h).symm⟩

/-- Appending a single non-barrier trace event preserves `RosterDiscipline`. -/
theorem rosterDisc_append_nonBarrier {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (x : Agent × Event)
    (hnb : ∀ c, c.IsBarrier → (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧
      ∀ cmp n m, x.2 ≠ .wait c cmp n m) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  by_cases hpost : post = []
  · subst hpost
    have h1 := List.append_inj_left' heq (by simp)
    have h2 := List.append_inj_right' heq (by simp)
    subst h1; simp only [List.cons.injEq, and_true] at h2; subst h2
    refine ⟨fun b hb hbc => absurd hbc ((hnb c hc).1 b hb), fun cmp n m _ hw _ => absurd hw ((hnb c hc).2 cmp n m)⟩
  · obtain ⟨post', z, rfl⟩ := list_eq_snoc_of_ne_nil hpost
    have htr : tr = pre ++ y :: post' := by
      have : pre ++ y :: (post' ++ [z]) = (pre ++ y :: post') ++ [z] := by simp [List.append_assoc]
      rw [this] at heq
      exact List.append_inj_left' heq (by simp)
    exact hr pre y post' htr c hc

/-- Appending a single first-round barrier arrival (0 prior arrivals) preserves `RosterDiscipline`. -/
theorem rosterDisc_append_arrive {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (a : Agent) (c : Counter) (m : Mode) (members : List Agent)
    (hroster : l.roster c = some members) (hnodup : members.Nodup) (hinit : l.initialCount c = 0)
    (hmem : a ∈ members) (hzero : Trace.arrivals tr a c = 0) :
    RosterDiscipline l (tr ++ [(a, .bump ⟨c, .add, 1, m⟩)]) := by
  intro pre y post heq c' hc'
  by_cases hpost : post = []
  · subst hpost
    have h1 := List.append_inj_left' heq (by simp)
    have h2 := List.append_inj_right' heq (by simp)
    subst h1; simp only [List.cons.injEq, and_true] at h2; subst h2
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb
    subst hb; subst hbc
    exact ⟨members, m, hroster, hnodup, hinit, hmem, rfl, Or.inl hzero⟩
  · obtain ⟨post', z, rfl⟩ := list_eq_snoc_of_ne_nil hpost
    have htr : tr = pre ++ y :: post' := by
      have : pre ++ y :: (post' ++ [z]) = (pre ++ y :: post') ++ [z] := by simp [List.append_assoc]
      rw [this] at heq
      exact List.append_inj_left' heq (by simp)
    exact hr pre y post' htr c' hc'

/-- Appending a single first-round barrier wait (1 prior arrival) preserves `RosterDiscipline`. -/
theorem rosterDisc_append_wait {P : Type} {l : Launch P} {tr : Trace}
    (hr : RosterDiscipline l tr) (a : Agent) (c : Counter) (m : Mode) (members : List Agent)
    (hroster : l.roster c = some members) (hmem : a ∈ members) (hone : Trace.arrivals tr a c = 1) :
    RosterDiscipline l (tr ++ [(a, .wait c .ge members.length m)]) := by
  intro pre y post heq c' hc'
  by_cases hpost : post = []
  · subst hpost
    have h1 := List.append_inj_left' heq (by simp)
    have h2 := List.append_inj_right' heq (by simp)
    subst h1; simp only [List.cons.injEq, and_true] at h2; subst h2
    refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp n m' members' hw hros => ?_⟩
    cases hw
    rw [hroster] at hros; cases hros
    exact ⟨hmem, rfl, by rw [hone]; omega, by simp [hone]⟩
  · obtain ⟨post', z, rfl⟩ := list_eq_snoc_of_ne_nil hpost
    have htr : tr = pre ++ y :: post' := by
      have : pre ++ y :: (post' ++ [z]) = (pre ++ y :: post') ++ [z] := by simp [List.append_assoc]
      rw [this] at heq
      exact List.append_inj_left' heq (by simp)
    exact hr pre y post' htr c' hc'

/-! ## Step Preservation: `inv_step_deliver`, `inv_step_segment`, `inv_step_fire` -/

theorem inv_step_deliver {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b) :
    ARInv G nbi w init { s with
      mem :=
        let data := o.values.getD (o.transfer.src.map s.mem.cell)
        let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) s.mem
        match b.counter with
        | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
        | _ => copied
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have ho_mem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨src, dst, hown, htr, hinit_st, hdel_f, hstart_hist, hvals⟩ := inv.pendShape o ho_mem
  have hb : b = ⟨.word (symmSigAddr G dst src), .set, 1, .shmem .release⟩ := by
    rw [htr] at bound; simpa [putTransfer] using bound.symm
  subst hb
  have hvals' : (o.values = if nbi then none
      else some ((List.finRange G.nElems).map (fun e => s.mem.cell (inputAddr G src e)))) ∨
      ∃ init' : DistState, o.values = some ((List.finRange G.nElems).map (fun e => init'.cell (inputAddr G src e))) ∧
        ∀ e, init'.cell (inputAddr G src e) = s.mem.cell (inputAddr G src e) := by
    cases nbi with
    | true => left; simpa using hvals
    | false =>
      right
      refine ⟨init, by simpa using hvals, fun e => (inv.inputMem src e).symm⟩
  have hcells := deliver_putTransfer_cells G nbi w s.toMachine src dst o.start old o.values hvals'
  dsimp only at hcells
  rw [← htr] at hcells
  obtain ⟨hcell_sig, hcell_buf, hcell_other⟩ := hcells
  set s' : Config (PC G) := { s with
    mem :=
      let data := o.values.getD (o.transfer.src.map s.mem.cell)
      let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) s.mem
      w.put copied (symmSigAddr G dst src) (.of .nat (SignalOp.set.apply old 1))
    pending := pre ++ post
    history := s.history ++ [.delivered o.owner o.transfer o.start] }
  have htr' : s'.trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [s', Machine.trace, Occurrence.event?]
  have hstart_lt : o.start < s.history.length := lt_length_of_getElem?_eq_some hstart_hist
  have hnoOldDel : ∀ (i st' : Nat), s.history[i]? ≠ some (Occurrence.delivered (agent G src (peerOwner G dst))
      (putTransfer G nbi src dst) st') := by
    intro i st' hi
    have := ((inv.delivPos src dst).2 i st' hi).1
    rw [hdel_f] at this; cases this
  have hnotInRest : ∀ o' ∈ pre ++ post, o'.transfer ≠ putTransfer G nbi src dst := by
    intro o' ho' heq
    have hcnt := inv.pendCount src dst
    rw [outstanding] at hcnt
    have h1 : (pre ++ o :: post).countP (fun x => decide (x.transfer = putTransfer G nbi src dst)) =
        (pre ++ post).countP (fun x => decide (x.transfer = putTransfer G nbi src dst)) + 1 := by
      simp [List.countP_append, htr]; omega
    have h2 : 0 < (pre ++ post).countP (fun x => decide (x.transfer = putTransfer G nbi src dst)) :=
      List.countP_pos_iff.mpr ⟨o', ho', decide_eq_true heq⟩
    simp only [hinit_st, hdel_f, and_self, ↓reduceIte] at hcnt
    omega
  have hnoWait : ∀ pid (i : Nat), s.history[i]? ≠ some (Occurrence.issued (agent G dst pid) (waitSigEv G dst pid src)) := by
    intro pid i hi
    have hw := (inv.waitSigPos dst pid src).2 i hi
    have hd := inv.waitSigMono dst src pid hw
    rw [hdel_f] at hd; cases hd
  refine ⟨st, (fun s' d' => if s' = src ∧ d' = dst then true else deliv s' d'), {
    stBounds := inv.stBounds
    pcActive := inv.pcActive
    pcInactive := inv.pcInactive
    delivImpliesInit := fun s' d' h => by
      by_cases hsd : s' = src ∧ d' = dst
      · rcases hsd with ⟨rfl, rfl⟩; exact hinit_st
      · simp [hsd] at h; exact inv.delivImpliesInit s' d' h
    pendShape := fun o' ho' => by
      have ho's : o' ∈ s.pending := by rw [outstanding]; simp [s'] at ho' ⊢; tauto
      obtain ⟨q', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o' ho's
      have hne : ¬ (q' = src ∧ d' = dst) := by
        rintro ⟨rfl, rfl⟩; exact hnotInRest o' (by simpa [s'] using ho') h2
      refine ⟨q', d', h1, h2, h3, by simp [hne, h4], snoc_lift h5, h6⟩
    pendCount := fun q' d' => by
      by_cases hsd : q' = src ∧ d' = dst
      · rcases hsd with ⟨rfl, rfl⟩
        simp only [s', and_self, ↓reduceIte, Bool.true_eq_false, and_false]
        exact List.countP_eq_zero.mpr (fun o' ho' => by
          simp [hnotInRest o' ho'])
      · have hne : putTransfer G nbi src dst ≠ putTransfer G nbi q' d' := fun heq =>
          hsd (by obtain ⟨rfl, rfl⟩ := putTransfer_inj heq; exact ⟨rfl, rfl⟩)
        have hcnt := inv.pendCount q' d'
        rw [outstanding] at hcnt
        have hcp : (pre ++ o :: post).countP (fun x => decide (x.transfer = putTransfer G nbi q' d')) =
            (pre ++ post).countP (fun x => decide (x.transfer = putTransfer G nbi q' d')) := by
          simp [List.countP_append, htr, hne]
        simpa [s', hsd, hcp] using hcnt
    barAllMono := inv.barAllMono
    gridBarMono := inv.gridBarMono
    waitSigMono := fun d' s' pid hw => by
      by_cases hsd : s' = src ∧ d' = dst
      · simp [hsd]
      · simp [hsd, inv.waitSigMono d' s' pid hw]
    barAllVal := by
      rw [htr', counter_value_snoc, htr]; simp only [Event.bump?, putTransfer, barAllCounter, reduceCtorEq, ↓reduceIte]
      exact inv.barAllVal
    gridBarVal := fun r => by
      rw [htr', counter_value_snoc, htr]; simp only [Event.bump?, putTransfer, gridBarCounter, reduceCtorEq, ↓reduceIte]
      exact inv.gridBarVal r
    preWaitVal := fun r pid => by
      rw [htr', counter_value_snoc, htr]; simp only [Event.bump?, putTransfer, preWaitPhaseCounter, reduceCtorEq, ↓reduceIte]
      exact inv.preWaitVal r pid
    postWaitVal := fun r pid => by
      rw [htr', counter_value_snoc, htr]; simp only [Event.bump?, putTransfer, postWaitPhaseCounter, reduceCtorEq, ↓reduceIte]
      exact inv.postWaitVal r pid
    inputMem := fun r e => by
      rw [hcell_other (inputAddr G r e) (inputAddr_ne_symmSigAddr r dst src e)
        (fun e' => inputAddr_ne_symmBufAddr r dst src e e')]
      exact inv.inputMem r e
    symmSigMem := fun d' q' => by
      by_cases hsd : q' = src ∧ d' = dst
      · rcases hsd with ⟨rfl, rfl⟩; simpa using hcell_sig
      · have hne : symmSigAddr G d' q' ≠ symmSigAddr G dst src := fun heq =>
          hsd (by obtain ⟨rfl, rfl⟩ := symmSigAddr_inj heq; exact ⟨rfl, rfl⟩)
        rw [hcell_other _ hne (fun e' => (symmBufAddr_ne_symmSigAddr dst src d' q' e').symm)]
        simpa [hsd] using inv.symmSigMem d' q'
    symmBufMem := fun d' q' e => by
      by_cases hsd : q' = src ∧ d' = dst
      · rcases hsd with ⟨rfl, rfl⟩
        simpa [inv.inputMem q' e] using hcell_buf e
      · have hne : ∀ e', symmBufAddr G d' q' e ≠ symmBufAddr G dst src e' := fun e' heq =>
          hsd (by obtain ⟨rfl, rfl, _⟩ := symmBufAddr_inj heq; exact ⟨rfl, rfl⟩)
        rw [hcell_other _ (symmBufAddr_ne_symmSigAddr d' q' dst src e) hne]
        simpa [hsd] using inv.symmBufMem d' q' e
    outputMem := fun r e => by
      rw [hcell_other _ (symmSigAddr_ne_outputAddr dst src r e).symm
        (fun e' => (symmBufAddr_ne_outputAddr dst src r e' e).symm)]
      exact inv.outputMem r e
    validHist := fun i oc hi => by
      rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
      · exact inv.validHist i oc hi'
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
          ⟨src, dst, o.start, by rw [hown, htr]⟩))))))))))))
    resetPos := fun r =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos r).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.resetPos r).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    resetUnique := fun r i j hi hj =>
      inv.resetUnique r i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    barAllArrPos := fun r =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos r).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.barAllArrPos r).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    barAllArrUnique := fun r i j hi hj =>
      inv.barAllArrUnique r i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    barAllWaitPos := fun r =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos r).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.barAllWaitPos r).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    barAllWaitUnique := fun r i j hi hj =>
      inv.barAllWaitUnique r i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    gridArrPos := fun r pid =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos r pid).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.gridArrPos r pid).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    gridArrUnique := fun r pid i j hi hj =>
      inv.gridArrUnique r pid i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    gridWaitPos := fun r pid =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos r pid).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.gridWaitPos r pid).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    gridWaitUnique := fun r pid i j hi hj =>
      inv.gridWaitUnique r pid i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    putPos := fun s' d' =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    putUnique := fun s' d' i j hi hj =>
      inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    delivPos := fun s' d' => by
      constructor
      · intro h
        by_cases hsd : s' = src ∧ d' = dst
        · rcases hsd with ⟨rfl, rfl⟩
          refine ⟨s.history.length, o.start, hstart_lt, snoc_lift hstart_hist, ?_⟩
          rw [getElem?_snoc_eq, hown, htr]
        · simp [hsd] at h
          obtain ⟨i, st', hlt, hst, hi⟩ := (inv.delivPos s' d').1 h
          exact ⟨i, st', hlt, snoc_lift hst, snoc_lift hi⟩
      · intro i st' hi
        rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
        · obtain ⟨hd, hstlt, hst⟩ := (inv.delivPos s' d').2 i st' hi'
          exact ⟨by by_cases hsd : s' = src ∧ d' = dst <;> simp [hsd, hd], hstlt, snoc_lift hst⟩
        · simp only [Occurrence.delivered.injEq] at heq
          obtain ⟨_, hteq, hsteq⟩ := heq
          rw [htr] at hteq
          obtain ⟨rfl, rfl⟩ := putTransfer_inj hteq
          subst hsteq
          exact ⟨by simp, hstart_lt, snoc_lift hstart_hist⟩
    delivUnique := fun s' d' i j s₁ s₂ hi hj => by
      rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
        rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
      · exact inv.delivUnique s' d' i j s₁ s₂ hi' hj'
      · simp only [Occurrence.delivered.injEq] at h2
        rw [htr] at h2; obtain ⟨rfl, rfl⟩ := putTransfer_inj h2.2.1
        exact (hnoOldDel i s₁ hi').elim
      · simp only [Occurrence.delivered.injEq] at h1
        rw [htr] at h1; obtain ⟨rfl, rfl⟩ := putTransfer_inj h1.2.1
        exact (hnoOldDel j s₂ hj').elim
      · rfl
    waitSigPos := fun d' pid s' =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d' pid s').1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.waitSigPos d' pid s').2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    reducePos := fun r pid hne =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos r pid hne).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.reducePos r pid hne).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    reduceUnique := fun r pid i j hne hi hj =>
      inv.reduceUnique r pid i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordResetBarArr := fun r i j hi hj =>
      inv.ordResetBarArr r i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordBarArrBarWait := fun r q i j hi hj =>
      inv.ordBarArrBarWait r q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordBarWaitGridArr := fun r i j hi hj =>
      inv.ordBarWaitGridArr r i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordGridArrGridWait := fun r p₁ p₂ i j hi hj =>
      inv.ordGridArrGridWait r p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordGridWaitPut := fun s' d' i j hi hj =>
      inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordGridWaitWaitSig := fun d' pid s' i j hi hj =>
      inv.ordGridWaitWaitSig d' pid s' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    ordDelivWaitSig := fun d' pid s' i j st' hi hj => by
      obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp)
      rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
      · exact inv.ordDelivWaitSig d' pid s' i j st' hi' hj'
      · simp only [Occurrence.delivered.injEq] at heq
        rw [htr] at heq; obtain ⟨rfl, rfl⟩ := putTransfer_inj heq.2.1
        exact (hnoWait pid j hj').elim
    ordWaitSigReduce := fun d' pid s' i j hne hi hj =>
      inv.ordWaitSigReduce d' pid s' i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    preWaitArrPos := fun r pid =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos r pid).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.preWaitArrPos r pid).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    preWaitArrUnique := fun r pid i j hi hj =>
      inv.preWaitArrUnique r pid i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    postWaitArrPos := fun r pid =>
      ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos r pid).1 h; ⟨i, snoc_lift hi⟩,
       fun i hi => (inv.postWaitArrPos r pid).2 i (snoc_eq_some_of_ne hi (by simp)).2⟩
    postWaitArrUnique := fun r pid i j hi hj =>
      inv.postWaitArrUnique r pid i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
    rosterDisc := by
      rw [htr']
      refine rosterDisc_append_nonBarrier inv.rosterDisc _ fun c hc => ?_
      refine ⟨fun b' hb' heq => ?_, fun _ _ _ hw => by cases hw⟩
      rw [htr] at hb'; simp [Event.bump?, putTransfer] at hb'; subst hb'; subst heq
      cases hc
  }⟩

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
