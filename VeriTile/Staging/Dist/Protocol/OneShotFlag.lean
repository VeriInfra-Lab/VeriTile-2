/- S6.3/#62. Proof of `OneShotFlag.oneShotFlag_correct`, per kernel and without
C3: an abstract state records how far the writer and each reader have got and
whether the put was delivered; an invariant over every reachable configuration
ties it to the cursors, the memory, the pending transfer and a monotone fragment
of happens-before, and every step lowers a measure. -/
import VeriTile.Staging.Dist.ProtocolSpec

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open private deliverMemory bumpMem from VeriTile.Dist.Exec

namespace OneShotFlag

/-! ### The writer and reader programs in closed form -/

def isPut (f : OneShotFlag) : Bool :=
  match f.publish with
  | .direct => false
  | .put .. => true

/-- The cells the writer stores before its last action. -/
def wStores (f : OneShotFlag) : List (Addr × MemCell) :=
  match f.publish with
  | .direct => f.chunk
  | .put .. => f.staged

def transfer (f : OneShotFlag) : Transfer :=
  match f.publish with
  | .direct => ⟨[], [], false, none⟩
  | .put _ nbi => ⟨f.staged.map Prod.fst, f.chunk.map Prod.fst, nbi,
      some ⟨.word f.flag, .set, 1, f.release⟩⟩

/-- The writer's last action: the flag write or the initiation of the put. -/
def lastEvent (f : OneShotFlag) : Event :=
  match f.publish with
  | .direct => .bump ⟨.word f.flag, .set, 1, f.release⟩
  | .put .. => .initiate f.transfer

def writerCode (f : OneShotFlag) : List Instr :=
  f.wStores.map (fun (p,v) => store p v) ++ [.emit f.lastEvent .noValue]

def copies (f : OneShotFlag) (a : Agent) (L : List (Addr × MemCell)) : List Instr :=
  L.map (fun (p,_) => .copy p (f.receipt a p))

def readerCode (f : OneShotFlag) (a : Agent) : List Instr :=
  wait (.word f.flag) .eq 1 f.acquire :: f.copies a f.chunk

theorem body_writer (f : OneShotFlag) : f.body f.writer = some f.writerCode := by
  unfold body writerCode wStores lastEvent transfer
  cases f.publish <;> simp [signal]

theorem body_reader (f : OneShotFlag) (one : f.writer ∉ f.readers) {a : Agent} (h : a ∈ f.readers) :
    f.body a = some (f.readerCode a) := by
  have : a ≠ f.writer := fun e => one (e ▸ h)
  simp [body, this, h, readerCode, copies]

theorem body_other (f : OneShotFlag) {a : Agent} (hw : a ≠ f.writer) (hr : a ∉ f.readers) :
    f.body a = none := by
  simp [body, hw, hr]

/-! ### Abstract state -/

inductive Ph where
  | ready
  | waiting
  | done
  deriving DecidableEq

structure St where
  wk : Nat
  wlast : Bool
  rw : Agent → Bool
  rk : Agent → Nat
  rmid : Agent → Bool
  delivered : Bool
  ph : Agent → Ph

def wCode (f : OneShotFlag) (st : St) : List Instr :=
  if st.wlast then [] else
    (f.wStores.drop st.wk).map (fun (p,v) => store p v) ++ [.emit f.lastEvent .noValue]

def midCode (f : OneShotFlag) (a : Agent) : List (Addr × MemCell) → List Instr
  | (p,v) :: rest => store (f.receipt a p) v :: f.copies a rest
  | [] => []

def rCode (f : OneShotFlag) (st : St) (a : Agent) : List Instr :=
  if st.rw a then
    (if st.rmid a then f.midCode a (f.chunk.drop (st.rk a)) else f.copies a (f.chunk.drop (st.rk a)))
  else f.readerCode a

def codeOf (f : OneShotFlag) (st : St) (a : Agent) : List Instr :=
  if a = f.writer then f.wCode st else if a ∈ f.readers then f.rCode st a else []

def initiated (f : OneShotFlag) (st : St) : Bool := f.isPut && st.wlast

def flagWritten (f : OneShotFlag) (st : St) : Bool := (st.wlast && !f.isPut) || st.delivered

def one : MemCell := .of .nat 1

/-- The writes performed so far, in a canonical order. -/
def expected (f : OneShotFlag) (st : St) : List (Addr × MemCell) :=
  f.wStores.take st.wk ++ (if st.wlast && !f.isPut then [(f.flag, one)] else []) ++
    (if st.delivered then f.chunk ++ [(f.flag, one)] else []) ++
    f.readers.flatMap (fun a => (f.receipts a).take (st.rk a))

def waitEm (f : OneShotFlag) (a : Agent) : Emission := ⟨a, .wait (.word f.flag) .eq 1 f.acquire, .noValue⟩
def loadEm (a : Agent) (p : Addr) : Emission := ⟨a, .access .load p .plain, .noValue⟩
def storeEm (a : Agent) (p : Addr) (v : MemCell) : Emission := ⟨a, .access .store p .plain, .store v⟩

/-- The occurrences that can be in the history in state `st`. -/
def Allowed (f : OneShotFlag) (st : St) : Occurrence → Prop
  | .segment _ r w => r = ∅ ∧ w = ∅
  | .issued a e =>
    (a = f.writer ∧ ((∃ pv ∈ f.wStores.take st.wk, e = storeEm a pv.1 pv.2) ∨
        (st.wlast = true ∧ e = ⟨a, f.lastEvent, .noValue⟩))) ∨
    (a ∈ f.readers ∧ st.rw a = true ∧ (e = f.waitEm a ∨ (∃ pv ∈ f.chunk, e = loadEm a pv.1) ∨
        (∃ pv ∈ f.chunk.take (st.rk a), e = storeEm a (f.receipt a pv.1) pv.2)))
  | .delivered a t _ => a = f.writer ∧ t = f.transfer ∧ st.delivered = true

def values (f : OneShotFlag) : Option (List MemCell) :=
  if f.transfer.nbi then none else some (f.staged.map Prod.snd)

/-! ### A monotone fragment of happens-before -/

inductive FHB {P : Type} (l : Launch P) (h : History) (p : Addr) : Nat → Nat → Prop
  | po {i j x y a} : i < j → h[i]? = some x → h[j]? = some y → x.program? = some a →
      y.program? = some a → FHB l h p i j
  | init {i j x a t} : i < j → h[i]? = some x → x.event? = some (a, .initiate t) →
      h[j]? = some (.delivered a t i) → FHB l h p i j
  | sync {i j x y r q c m} : h[i]? = some x → h[j]? = some y → x.event? = some r →
      y.event? = some q → r.2.releaseOf? = some (c, m) → ReadsFrom h i j c →
      SyncEdge l.reach p r q → FHB l h p i j
  | trans {i j k} : FHB l h p i j → FHB l h p j k → FHB l h p i k

theorem FHB.toHB {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (e : FHB l h p i j) : HB l h p i j := by
  induction e with
  | po lt hx hy px py => exact .single ⟨_, _, hx, hy, lt, Or.inl ⟨_, px, py⟩⟩
  | init lt hx ex hy => exact .single ⟨_, _, hx, hy, lt, Or.inr (Or.inr (Or.inl ⟨_, _, ex, rfl⟩))⟩
  | sync hx hy ex ey rel rf edge =>
    exact SyncEdge.hb_of_readsFrom edge (by simp [hx, ex]) (by simp [hy, ey]) rel rf
  | trans _ _ ih1 ih2 => exact HB.trans ih1 ih2

theorem FHB.mono {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (e : FHB l h p i j) (extra : List Occurrence) : FHB l (h ++ extra) p i j := by
  have keep : ∀ {k x}, h[k]? = some x → (h ++ extra)[k]? = some x := fun hk => by
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hk).1]; exact hk
  induction e with
  | po lt hx hy px py => exact .po lt (keep hx) (keep hy) px py
  | init lt hx ex hy => exact .init lt (keep hx) ex (keep hy)
  | sync hx hy ex ey rel rf edge =>
    refine .sync (keep hx) (keep hy) ex ey rel ⟨rf.1, fun k z ik kj hz => ?_, rf.2.2⟩ edge
    have hj := (List.getElem?_eq_some_iff.mp hy).1
    rw [List.getElem?_append_left (by omega)] at hz
    exact rf.2.1 k z ik kj hz
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-! ### The invariant -/

def CurAt {P : Type} (enc : List Instr → P) (a : Agent) (code : List Instr) :
    Ph → Option (Cursor P) → Prop
  | .ready, pc => pc = some (.ready (enc code))
  | .waiting, pc => code ≠ [] ∧ pc = (nextAction a enc code).cursor
  | .done, pc => pc = none ∧ code = []

def NoRace {P : Type} (l : Launch P) (h : History) : Prop :=
  ∀ i j x y p k k' m m', i < j → h[i]? = some x → h[j]? = some y →
    x.access p k m → y.access p k' m' → (k.writes = true ∨ k'.writes = true) →
    ¬ Mode.AtomicFor x.owner y.owner m m' → FHB l h p i j

def WritesBefore {P : Type} (l : Launch P) (h : History) (keys : List Addr) (j : Nat) : Prop :=
  ∀ i y p k m, h[i]? = some y → y.access p k m → k.writes = true → p ∈ keys → FHB l h p i j

def FlagAt {P : Type} (f : OneShotFlag) (l : Launch P) (h : History) (iF : Nat) : Prop :=
  ∃ x ev, h[iF]? = some x ∧ x.event? = some (f.writer, ev) ∧
    ev.releaseOf? = some (.word f.flag, f.release) ∧
    (∀ i y k m, h[i]? = some y → y.access f.flag k m → k.writes = true → i = iF) ∧
    (∀ i y p k m, h[i]? = some y → y.access p k m → k.writes = true →
      p ∈ f.chunk.map Prod.fst → i = iF ∨ FHB l h p i iF)

def InitAt {P : Type} (f : OneShotFlag) (l : Launch P) (h : History) (iI : Nat) : Prop :=
  ∃ x, h[iI]? = some x ∧ x.program? = some f.writer ∧
    x.event? = some (f.writer, .initiate f.transfer) ∧ WritesBefore l h (f.staged.map Prod.fst) iI

def WaitAt {P : Type} (f : OneShotFlag) (l : Launch P) (h : History) (a : Agent) (iw : Nat) : Prop :=
  ∃ x, h[iw]? = some x ∧ x.program? = some a ∧ WritesBefore l h (f.chunk.map Prod.fst) iw

/-- Bookkeeping facts about the abstract state alone. -/
structure Shape (f : OneShotFlag) (st : St) : Prop where
  nonpart : ∀ a, f.body a = none → st.ph a = .done
  wkLe : st.wk ≤ f.wStores.length
  wlastFull : st.wlast = true → st.wk = f.wStores.length
  rdr : ∀ a, st.rw a = true → a ∈ f.readers ∧ f.flagWritten st = true
  rkLe : ∀ a, st.rk a + (if st.rmid a then 1 else 0) ≤ f.chunk.length
  fresh : ∀ a, st.rw a = false → st.rk a = 0 ∧ st.rmid a = false
  delivInit : st.delivered = true → f.initiated st = true

structure Inv {P : Type} (f : OneShotFlag) (l : Launch P) (s : DistState)
    (enc : Agent → List Instr → P) (c : Config P) (st : St) : Prop where
  shape : f.Shape st
  cur : ∀ a, CurAt (enc a) a (f.codeOf st a) (st.ph a) (c.pc a)
  suf : ∀ a entry, f.body a = some entry → Suffix entry (f.codeOf st a)
  mem : ∃ log : List (Addr × MemCell),
    c.mem = log.foldl (fun m e => l.cells.put m e.1 e.2) s ∧ log.Perm (f.expected st)
  allowed : ∀ x ∈ c.history, f.Allowed st x
  noRace : NoRace l c.history
  flagFact : f.flagWritten st = true → ∃ iF, f.FlagAt l c.history iF
  waitFact : ∀ a, st.rw a = true → ∃ iw, f.WaitAt l c.history a iw
  initFact : f.initiated st = true → ∃ iI, f.InitAt l c.history iI ∧
    (st.delivered = false → c.pending = [⟨f.writer, f.transfer, iI, f.values⟩])
  pendNil : (f.initiated st && !st.delivered) = false → c.pending = []
  inits : ∀ t, c.trace.countP (fun x => x.2 = .initiate t) =
    if t = f.transfer ∧ f.initiated st = true then 1 else 0
  comps : ∀ t, c.trace.countP (fun x => x.2 = .complete t) =
    if t = f.transfer ∧ st.delivered = true then 1 else 0

/-! ### List, memory and history facts -/

theorem cell_foldl_out (w : CellWrites) : ∀ (L : List (Addr × MemCell)) (σ : DistState) (q : Addr),
    q ∉ L.map Prod.fst → (L.foldl (fun m e => w.put m e.1 e.2) σ).cell q = σ.cell q
  | [], _, _, _ => rfl
  | x :: L, σ, q, h => by
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [List.foldl_cons]
    rw [cell_foldl_out w L _ q h.2, w.read_other _ _ _ _ h.1]

theorem cell_foldl_mem (w : CellWrites) : ∀ (L : List (Addr × MemCell)) (σ : DistState),
    (L.map Prod.fst).Nodup → ∀ e ∈ L, (L.foldl (fun m e => w.put m e.1 e.2) σ).cell e.1 = e.2
  | [], _, _, _, h => by cases h
  | x :: L, σ, nd, e, he => by
    simp only [List.map_cons, List.nodup_cons] at nd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp he with rfl | he
    · exact (cell_foldl_out w L _ e.1 nd.1).trans (w.read_same _ _ _)
    · exact cell_foldl_mem w L _ nd.2 e he

/-- Writes to pairwise distinct cells commute, so a permutation leaves the result. -/
theorem foldl_perm (w : CellWrites) {L L' : List (Addr × MemCell)} (p : L.Perm L')
    (nd : (L.map Prod.fst).Nodup) (σ : DistState) :
    L.foldl (fun m e => w.put m e.1 e.2) σ = L'.foldl (fun m e => w.put m e.1 e.2) σ := by
  refine p.foldl_eq' (fun x hx y hy z => ?_) σ
  by_cases e : x = y
  · subst e; rfl
  · have : x.1 ≠ y.1 := fun h => e (List.inj_on_of_nodup_map nd hx hy h)
    exact w.commute z x.1 y.1 x.2 y.2 this

theorem mem_take_mono {α : Type} {L : List α} {m n : Nat} (h : m ≤ n) {x : α}
    (hx : x ∈ L.take m) : x ∈ L.take n := by
  have : L.take m = (L.take n).take m := by rw [List.take_take, Nat.min_eq_left h]
  rw [this] at hx; exact List.mem_of_mem_take hx

/-- The element at position `k` of a list with distinct keys is not among the first `k`. -/
theorem not_mem_take_of_drop {L : List (Addr × MemCell)} (nd : (L.map Prod.fst).Nodup) {k : Nat}
    {x : Addr × MemCell} {rest : List (Addr × MemCell)} (hd : L.drop k = x :: rest)
    {y : Addr × MemCell} (hy : y ∈ L.take k) : y.1 ≠ x.1 := by
  have split := List.take_append_drop k L
  rw [hd] at split
  rw [← split, List.map_append, List.nodup_append] at nd
  exact nd.2.2 _ (List.mem_map_of_mem hy) _ (by simp)

theorem take_succ_of_drop {α : Type} {L : List α} {k : Nat} {x : α} {rest : List α}
    (hd : L.drop k = x :: rest) : L.take (k + 1) = L.take k ++ [x] := by
  have hk : k < L.length := by
    have := congrArg List.length hd; simp at this; omega
  rw [List.drop_eq_getElem_cons hk] at hd
  cases hd
  rw [← List.concat_eq_append, List.take_concat_get hk]

theorem drop_succ_of_drop {α : Type} {L : List α} {k : Nat} {x : α} {rest : List α}
    (hd : L.drop k = x :: rest) : L.drop (k + 1) = rest := by
  rw [← List.drop_drop, hd]; rfl

theorem getElem?_snoc_lt {h : History} {x : Occurrence} {i : Nat} (hi : i < h.length) :
    (h ++ [x])[i]? = h[i]? := List.getElem?_append_left hi

theorem snoc_cases {h : History} {x y : Occurrence} {i : Nat} (hy : (h ++ [x])[i]? = some y) :
    (i < h.length ∧ h[i]? = some y) ∨ (i = h.length ∧ y = x) := by
  have hl := (List.getElem?_eq_some_iff.mp hy).1
  simp only [List.length_append, List.length_singleton] at hl
  by_cases lt : i < h.length
  · exact Or.inl ⟨lt, by rwa [getElem?_snoc_lt lt] at hy⟩
  · have e : i = h.length := by omega
    subst e
    rw [List.getElem?_concat_length] at hy
    exact Or.inr ⟨rfl, (Option.some.inj hy).symm⟩

theorem NoRace.snoc {P : Type} {l : Launch P} {h : History} {x : Occurrence} (nr : NoRace l h)
    (new : ∀ i y p k k' m m', h[i]? = some y → y.access p k m → x.access p k' m' →
      (k.writes = true ∨ k'.writes = true) → ¬ Mode.AtomicFor y.owner x.owner m m' →
      FHB l (h ++ [x]) p i h.length) : NoRace l (h ++ [x]) := by
  intro i j y z p k k' m m' lt hy hz ay az w na
  rcases snoc_cases hz with ⟨jl, hz⟩ | ⟨rfl, rfl⟩
  · rw [getElem?_snoc_lt (by omega)] at hy
    exact (nr i j y z p k k' m m' lt hy hz ay az w na).mono [x]
  · rw [getElem?_snoc_lt lt] at hy
    exact new i y p k k' m m' hy ay az w na

theorem WritesBefore.snoc {P : Type} {l : Launch P} {h : History} {keys : List Addr} {j : Nat}
    {x : Occurrence} (wb : WritesBefore l h keys j)
    (nx : ∀ p k m, x.access p k m → k.writes = true → p ∉ keys) :
    WritesBefore l (h ++ [x]) keys j := by
  intro i y p k m hy acc w mem
  rcases snoc_cases hy with ⟨_, hy⟩ | ⟨_, rfl⟩
  · exact (wb i y p k m hy acc w mem).mono [x]
  · exact absurd mem (nx p k m acc w)

theorem FlagAt.snoc {P : Type} {f : OneShotFlag} {l : Launch P} {h : History} {iF : Nat}
    {x : Occurrence} (fa : f.FlagAt l h iF)
    (nf : ∀ k m, x.access f.flag k m → k.writes = true → False)
    (nc : ∀ p k m, x.access p k m → k.writes = true → p ∉ f.chunk.map Prod.fst) :
    f.FlagAt l (h ++ [x]) iF := by
  obtain ⟨y, ev, hy, ey, rel, uniq, before⟩ := fa
  have hl := (List.getElem?_eq_some_iff.mp hy).1
  refine ⟨y, ev, by rw [getElem?_snoc_lt hl]; exact hy, ey, rel, ?_, ?_⟩
  · intro i z k m hz acc w
    rcases snoc_cases hz with ⟨_, hz⟩ | ⟨_, rfl⟩
    · exact uniq i z k m hz acc w
    · exact (nf k m acc w).elim
  · intro i z p k m hz acc w mem
    rcases snoc_cases hz with ⟨_, hz⟩ | ⟨_, rfl⟩
    · exact (before i z p k m hz acc w mem).imp id (fun e => e.mono [x])
    · exact absurd mem (nc p k m acc w)

theorem InitAt.snoc {P : Type} {f : OneShotFlag} {l : Launch P} {h : History} {iI : Nat}
    {x : Occurrence} (ia : f.InitAt l h iI)
    (ns : ∀ p k m, x.access p k m → k.writes = true → p ∉ f.staged.map Prod.fst) :
    f.InitAt l (h ++ [x]) iI := by
  obtain ⟨y, hy, py, ey, wb⟩ := ia
  exact ⟨y, by rw [getElem?_snoc_lt (List.getElem?_eq_some_iff.mp hy).1]; exact hy, py, ey, wb.snoc ns⟩

theorem WaitAt.snoc {P : Type} {f : OneShotFlag} {l : Launch P} {h : History} {a : Agent} {iw : Nat}
    {x : Occurrence} (wa : f.WaitAt l h a iw)
    (nc : ∀ p k m, x.access p k m → k.writes = true → p ∉ f.chunk.map Prod.fst) :
    f.WaitAt l (h ++ [x]) a iw := by
  obtain ⟨y, hy, py, wb⟩ := wa
  exact ⟨y, by rw [getElem?_snoc_lt (List.getElem?_eq_some_iff.mp hy).1]; exact hy, py, wb.snoc nc⟩

/-! ### Distinct cells -/

theorem receipts_eq (f : OneShotFlag) (a : Agent) :
    f.receipts a = f.chunk.map (fun pv => (f.receipt a pv.1, pv.2)) := by
  simp only [receipts]

structure Sep (f : OneShotFlag) : Prop where
  ck : (f.chunk.map Prod.fst).Nodup
  sk : (f.staged.map Prod.fst).Nodup
  flag_ck : f.flag ∉ f.chunk.map Prod.fst
  flag_sk : f.flag ∉ f.staged.map Prod.fst
  sk_ck : ∀ p ∈ f.staged.map Prod.fst, p ∉ f.chunk.map Prod.fst
  r_flag : ∀ a ∈ f.readers, ∀ pv ∈ f.chunk, f.receipt a pv.1 ≠ f.flag
  r_ck : ∀ a ∈ f.readers, ∀ pv ∈ f.chunk, f.receipt a pv.1 ∉ f.chunk.map Prod.fst
  r_sk : ∀ a ∈ f.readers, ∀ pv ∈ f.chunk, f.receipt a pv.1 ∉ f.staged.map Prod.fst
  r_inj : ∀ a ∈ f.readers, ∀ b ∈ f.readers, ∀ pv ∈ f.chunk, ∀ qv ∈ f.chunk,
    f.receipt a pv.1 = f.receipt b qv.1 → a = b ∧ pv = qv

theorem seq_keys (f : OneShotFlag) : f.sequentialWrites.map Prod.fst =
    f.staged.map Prod.fst ++ f.chunk.map Prod.fst ++ [f.flag] ++
      f.readers.flatMap (fun a => f.chunk.map fun pv => f.receipt a pv.1) := by
  simp [sequentialWrites, receipts_eq, List.map_flatMap, Function.comp_def]

theorem flatMap_map_inj {α β γ : Type} {M : List β} {g : α → β → γ} {L : List α}
    (nd : (L.flatMap fun a => M.map (g a)).Nodup) {a b : α} {x y : β}
    (ha : a ∈ L) (hb : b ∈ L) (hx : x ∈ M) (hy : y ∈ M) (e : g a x = g b y) : a = b ∧ x = y := by
  induction L with
  | nil => cases ha
  | cons c L ih =>
    rw [List.flatMap_cons, List.nodup_append] at nd
    obtain ⟨n1, n2, d⟩ := nd
    have inR : ∀ {u z}, u ∈ L → z ∈ M → g u z ∈ L.flatMap fun a => M.map (g a) :=
      fun hu hz => List.mem_flatMap.mpr ⟨_, hu, List.mem_map_of_mem hz⟩
    rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
    · exact ⟨rfl, List.inj_on_of_nodup_map n1 hx hy e⟩
    · exact absurd e (d _ (List.mem_map_of_mem hx) _ (inR hb' hy))
    · exact absurd e.symm (d _ (List.mem_map_of_mem hy) _ (inR ha' hx))
    · exact ih n2 ha' hb'

theorem sep_of (f : OneShotFlag) (nd : (f.sequentialWrites.map Prod.fst).Nodup) : f.Sep := by
  rw [seq_keys] at nd
  obtain ⟨n123, nR, dR⟩ := List.nodup_append.mp nd
  obtain ⟨n12, -, dF⟩ := List.nodup_append.mp n123
  obtain ⟨sk, ck, dSC⟩ := List.nodup_append.mp n12
  have inR : ∀ a ∈ f.readers, ∀ pv ∈ f.chunk,
      f.receipt a pv.1 ∈ f.readers.flatMap (fun a => f.chunk.map fun pv => f.receipt a pv.1) :=
    fun a ha pv hpv => List.mem_flatMap.mpr ⟨a, ha, List.mem_map_of_mem hpv⟩
  have fl : f.flag ∈ f.staged.map Prod.fst ++ f.chunk.map Prod.fst ++ [f.flag] :=
    List.mem_append.mpr (Or.inr (List.mem_singleton_self _))
  exact ⟨ck, sk,
    fun h => dF _ (List.mem_append.mpr (Or.inr h)) _ (List.mem_singleton_self _) rfl,
    fun h => dF _ (List.mem_append.mpr (Or.inl h)) _ (List.mem_singleton_self _) rfl,
    fun p hp hc => dSC p hp p hc rfl,
    fun a ha pv hpv e => dR _ fl _ (inR a ha pv hpv) e.symm,
    fun a ha pv hpv h => dR _ (List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inr h))))
      _ (inR a ha pv hpv) rfl,
    fun a ha pv hpv h => dR _ (List.mem_append.mpr (Or.inl (List.mem_append.mpr (Or.inl h))))
      _ (inR a ha pv hpv) rfl,
    fun a ha b hb pv hpv qv hqv e =>
      flatMap_map_inj (g := fun a pv => f.receipt a pv.1) nR ha hb hpv hqv e⟩

/-! ### Who accesses which cell -/

theorem access_cases (f : OneShotFlag) {st : St} {y : Occurrence} {q : Addr} {k : AccessKind}
    {m : Mode} (al : f.Allowed st y) (acc : y.access q k m) :
    (∃ pv ∈ f.wStores.take st.wk, y = .issued f.writer (storeEm f.writer pv.1 pv.2) ∧
      q = pv.1 ∧ k = .store ∧ m = .plain) ∨
    (st.wlast = true ∧ y = .issued f.writer ⟨f.writer, f.lastEvent, .noValue⟩ ∧
      (k, q, m) ∈ f.lastEvent.accesses) ∨
    (∃ a ∈ f.readers, st.rw a = true ∧
      ((y = .issued a (f.waitEm a) ∧ q = f.flag ∧ k = .load ∧ m = f.acquire) ∨
       (∃ pv ∈ f.chunk, y = .issued a (loadEm a pv.1) ∧ q = pv.1 ∧ k = .load ∧ m = .plain) ∨
       (∃ pv ∈ f.chunk.take (st.rk a), y = .issued a (storeEm a (f.receipt a pv.1) pv.2) ∧
         q = f.receipt a pv.1 ∧ k = .store ∧ m = .plain))) ∨
    (st.delivered = true ∧ ∃ i, y = .delivered f.writer f.transfer i ∧
      (k, q, m) ∈ (Event.complete f.transfer).accesses) := by
  cases y with
  | segment a r w =>
    obtain ⟨rfl, rfl⟩ := al
    cases k <;> cases m <;> simp [Occurrence.access] at acc
  | issued a e =>
    rcases al with ⟨rfl, ⟨pv, hpv, rfl⟩ | ⟨hw, rfl⟩⟩ | ⟨ha, hrw, rfl | ⟨pv, hpv, rfl⟩ | ⟨pv, hpv, rfl⟩⟩
    · simp only [Occurrence.access, storeEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inl ⟨pv, hpv, rfl, rfl, rfl, rfl⟩
    · exact Or.inr (Or.inl ⟨hw, rfl, acc⟩)
    · simp only [Occurrence.access, waitEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inr (Or.inr (Or.inl ⟨a, ha, hrw, Or.inl ⟨rfl, rfl, rfl, rfl⟩⟩))
    · simp only [Occurrence.access, loadEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inr (Or.inr (Or.inl ⟨a, ha, hrw, Or.inr (Or.inl ⟨pv, hpv, rfl, rfl, rfl, rfl⟩)⟩))
    · simp only [Occurrence.access, storeEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨rfl, rfl, rfl⟩ := acc
      exact Or.inr (Or.inr (Or.inl ⟨a, ha, hrw, Or.inr (Or.inr ⟨pv, hpv, rfl, rfl, rfl, rfl⟩)⟩))
  | delivered a t i =>
    obtain ⟨rfl, rfl, hd⟩ := al
    exact Or.inr (Or.inr (Or.inr ⟨hd, i, rfl, acc⟩))

theorem wStores_direct {f : OneShotFlag} (h : f.isPut = false) : f.wStores = f.chunk := by
  unfold isPut at h; unfold wStores; cases hp : f.publish <;> simp_all

theorem wStores_put {f : OneShotFlag} (h : f.isPut = true) : f.wStores = f.staged := by
  unfold isPut at h; unfold wStores; cases hp : f.publish <;> simp_all

theorem staged_direct {f : OneShotFlag} (h : f.isPut = false) : f.staged = [] := by
  unfold isPut at h; unfold staged; cases hp : f.publish <;> simp_all

theorem lastEvent_direct {f : OneShotFlag} (h : f.isPut = false) :
    f.lastEvent = .bump ⟨.word f.flag, .set, 1, f.release⟩ := by
  unfold isPut at h; unfold lastEvent; cases hp : f.publish <;> simp_all

theorem lastEvent_put {f : OneShotFlag} (h : f.isPut = true) :
    f.lastEvent = .initiate f.transfer := by
  unfold isPut at h; unfold lastEvent; cases hp : f.publish <;> simp_all

theorem transfer_put {f : OneShotFlag} (h : f.isPut = true) :
    f.transfer.src = f.staged.map Prod.fst ∧ f.transfer.dst = f.chunk.map Prod.fst ∧
      f.transfer.completion = some ⟨.word f.flag, .set, 1, f.release⟩ := by
  unfold isPut at h; unfold transfer; cases hp : f.publish <;> simp_all

theorem staged_put {f : OneShotFlag} (h : f.isPut = true) :
    f.staged.map Prod.snd = f.chunk.map Prod.snd ∧ f.staged.length = f.chunk.length := by
  unfold isPut at h; unfold staged; cases hp : f.publish <;> simp_all [Function.comp_def]

theorem wStores_keys (f : OneShotFlag) (p : Addr) (h : p ∈ f.wStores.map Prod.fst) :
    (f.isPut = false ∧ p ∈ f.chunk.map Prod.fst) ∨ (f.isPut = true ∧ p ∈ f.staged.map Prod.fst) := by
  cases hp : f.isPut
  · exact Or.inl ⟨rfl, by rwa [wStores_direct hp] at h⟩
  · exact Or.inr ⟨rfl, by rwa [wStores_put hp] at h⟩

theorem lastEvent_access {f : OneShotFlag} {k : AccessKind} {q : Addr} {m : Mode}
    (h : (k, q, m) ∈ f.lastEvent.accesses) :
    (f.isPut = false ∧ k = .store ∧ q = f.flag ∧ m = f.release) ∨
    (f.isPut = true ∧ k = .load ∧ q ∈ f.staged.map Prod.fst ∧ m = .plain) := by
  cases hp : f.isPut
  · rw [lastEvent_direct hp] at h
    simp [Event.accesses, Bump.accesses, SignalOp.kind] at h
    exact Or.inl ⟨rfl, h⟩
  · rw [lastEvent_put hp] at h
    simp only [Event.accesses] at h
    rw [(transfer_put hp).1] at h
    split at h
    · cases h
    · obtain ⟨q', hq, e⟩ := List.mem_map.mp h
      cases e; exact Or.inr ⟨rfl, rfl, hq, rfl⟩

theorem complete_access {f : OneShotFlag} (hp : f.isPut = true) {k : AccessKind} {q : Addr} {m : Mode}
    (h : (k, q, m) ∈ (Event.complete f.transfer).accesses) :
    (k = .store ∧ q ∈ f.chunk.map Prod.fst ∧ m = .plain) ∨
    (f.transfer.nbi = true ∧ k = .load ∧ q ∈ f.staged.map Prod.fst ∧ m = .plain) ∨
    (k = .store ∧ q = f.flag ∧ m = f.release) := by
  obtain ⟨src, dst, comp⟩ := transfer_put hp
  simp only [Event.accesses, src, dst, comp, List.mem_append] at h
  rcases h with (h | h) | h
  · obtain ⟨q', hq, e⟩ := List.mem_map.mp h
    cases e; exact Or.inl ⟨rfl, hq, rfl⟩
  · split at h
    · rename_i nbi
      obtain ⟨q', hq, e⟩ := List.mem_map.mp h
      cases e; exact Or.inr (Or.inl ⟨nbi, rfl, hq, rfl⟩)
    · cases h
  · simp [Bump.accesses, SignalOp.kind] at h
    exact Or.inr (Or.inr h)

theorem wStores_nodup {f : OneShotFlag} (sep : f.Sep) : (f.wStores.map Prod.fst).Nodup := by
  cases hp : f.isPut
  · rw [wStores_direct hp]; exact sep.ck
  · rw [wStores_put hp]; exact sep.sk

theorem flag_not_wStores {f : OneShotFlag} (sep : f.Sep) {pv : Addr × MemCell}
    (h : pv ∈ f.wStores) : pv.1 ≠ f.flag := by
  intro e
  rcases f.wStores_keys pv.1 (List.mem_map_of_mem h) with ⟨_, hm⟩ | ⟨_, hm⟩
  · exact sep.flag_ck (e ▸ hm)
  · exact sep.flag_sk (e ▸ hm)

theorem Shape.not_rw {f : OneShotFlag} {st : St} (sh : f.Shape st) (nf : f.flagWritten st = false)
    (a : Agent) : st.rw a = false := by
  cases h : st.rw a
  · rfl
  · have := (sh.rdr a h).2; rw [nf] at this; cases this

theorem Shape.isPut_of_delivered {f : OneShotFlag} {st : St} (sh : f.Shape st)
    (h : st.delivered = true) : f.isPut = true := by
  have := sh.delivInit h; simp [initiated] at this; exact this.1

/-- Only the flag write writes the flag, and it is the writer's. -/
theorem flag_writer {f : OneShotFlag} {st : St} (sh : f.Shape st) (sep : f.Sep) {y : Occurrence}
    {k : AccessKind} {m : Mode} (al : f.Allowed st y) (acc : y.access f.flag k m)
    (w : k.writes = true) : y.owner = f.writer ∧ m = f.release ∧ f.flagWritten st = true := by
  rcases access_cases f al acc with ⟨pv, hpv, -, e, -⟩ | ⟨hw, rfl, ha⟩ |
      ⟨a, ha, -, ⟨-, -, rfl, -⟩ | ⟨pv, -, -, -, rfl, -⟩ | ⟨pv, hpv, -, e, -⟩⟩ | ⟨hd, i, rfl, ha⟩
  · exact absurd e.symm (flag_not_wStores sep (List.mem_of_mem_take hpv))
  · rcases lastEvent_access ha with ⟨hp, -, -, rfl⟩ | ⟨-, rfl, -⟩
    · exact ⟨rfl, rfl, by simp [flagWritten, hw, hp]⟩
    · simp [AccessKind.writes] at w
  · simp [AccessKind.writes] at w
  · simp [AccessKind.writes] at w
  · exact absurd e.symm (sep.r_flag a ha pv (List.mem_of_mem_take hpv))
  · rcases complete_access (sh.isPut_of_delivered hd) ha with ⟨-, hm, -⟩ | ⟨-, rfl, -⟩ | ⟨-, -, rfl⟩
    · exact absurd hm sep.flag_ck
    · simp [AccessKind.writes] at w
    · exact ⟨rfl, rfl, by simp [flagWritten, hd]⟩

/-- Who accesses a chunk cell. -/
theorem chunk_access {f : OneShotFlag} {st : St} (sh : f.Shape st) (sep : f.Sep) {y : Occurrence}
    {p : Addr} {k : AccessKind} {m : Mode} (al : f.Allowed st y) (acc : y.access p k m)
    (hp : p ∈ f.chunk.map Prod.fst) :
    (f.isPut = false ∧ ∃ pv ∈ f.wStores.take st.wk,
      y = .issued f.writer (storeEm f.writer pv.1 pv.2) ∧ p = pv.1) ∨
    (st.delivered = true ∧ ∃ i, y = .delivered f.writer f.transfer i) ∨
    (∃ a, st.rw a = true ∧ y.program? = some a ∧ k = .load) := by
  rcases access_cases f al acc with ⟨pv, hpv, rfl, rfl, -⟩ | ⟨hw, rfl, ha⟩ |
      ⟨a, ha, hrw, ⟨rfl, rfl, rfl, -⟩ | ⟨pv, -, rfl, -, rfl, -⟩ | ⟨pv, hpv, -, rfl, -⟩⟩ | ⟨hd, i, rfl, -⟩
  · rcases f.wStores_keys _ (List.mem_map_of_mem (List.mem_of_mem_take hpv)) with ⟨h, -⟩ | ⟨-, h⟩
    · exact Or.inl ⟨h, pv, hpv, rfl, rfl⟩
    · exact absurd hp (sep.sk_ck _ h)
  · rcases lastEvent_access ha with ⟨-, -, rfl, -⟩ | ⟨-, -, h, -⟩
    · exact absurd hp sep.flag_ck
    · exact absurd hp (sep.sk_ck _ h)
  · exact absurd hp sep.flag_ck
  · exact Or.inr (Or.inr ⟨a, hrw, rfl, rfl⟩)
  · exact absurd hp (sep.r_ck a ha pv (List.mem_of_mem_take hpv))
  · exact Or.inr (Or.inl ⟨hd, i, rfl⟩)

/-- Who accesses a staging cell. -/
theorem staged_access {f : OneShotFlag} {st : St} (sh : f.Shape st) (sep : f.Sep) {y : Occurrence}
    {p : Addr} {k : AccessKind} {m : Mode} (al : f.Allowed st y) (acc : y.access p k m)
    (hp : p ∈ f.staged.map Prod.fst) :
    (∃ pv ∈ f.wStores.take st.wk, y = .issued f.writer (storeEm f.writer pv.1 pv.2) ∧ p = pv.1) ∨
    (st.wlast = true ∧ k = .load) ∨ (st.delivered = true ∧ k = .load) := by
  rcases access_cases f al acc with ⟨pv, hpv, rfl, rfl, -⟩ | ⟨hw, rfl, ha⟩ |
      ⟨a, ha, hrw, ⟨rfl, rfl, rfl, -⟩ | ⟨pv, hpv, rfl, rfl, rfl, -⟩ | ⟨pv, hpv, -, rfl, -⟩⟩ | ⟨hd, i, rfl, ha⟩
  · exact Or.inl ⟨pv, hpv, rfl, rfl⟩
  · rcases lastEvent_access ha with ⟨-, -, rfl, -⟩ | ⟨-, rfl, -, -⟩
    · exact absurd hp sep.flag_sk
    · exact Or.inr (Or.inl ⟨hw, rfl⟩)
  · exact absurd hp sep.flag_sk
  · exact absurd (List.mem_map_of_mem hpv) (sep.sk_ck _ hp)
  · exact absurd hp (sep.r_sk a ha pv (List.mem_of_mem_take hpv))
  · rcases complete_access (sh.isPut_of_delivered hd) ha with ⟨-, hm, -⟩ | ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩
    · exact absurd hm (sep.sk_ck _ hp)
    · exact Or.inr (Or.inr ⟨hd, rfl⟩)
    · exact absurd hp sep.flag_sk

/-- Only reader `a` accesses its receipt cells, by its own earlier stores. -/
theorem receipt_access {f : OneShotFlag} {st : St} (sh : f.Shape st) (sep : f.Sep) {y : Occurrence}
    {a : Agent} (ha : a ∈ f.readers) {pv : Addr × MemCell} (hpv : pv ∈ f.chunk) {k : AccessKind}
    {m : Mode} (al : f.Allowed st y) (acc : y.access (f.receipt a pv.1) k m) :
    pv ∈ f.chunk.take (st.rk a) := by
  rcases access_cases f al acc with ⟨qv, hqv, -, e, -⟩ | ⟨hw, rfl, hb⟩ |
      ⟨b, hb, hrw, ⟨-, e, -⟩ | ⟨qv, hqv, -, e, -⟩ | ⟨qv, hqv, -, e, -⟩⟩ | ⟨hd, i, rfl, hb⟩
  · rcases f.wStores_keys _ (List.mem_map_of_mem (List.mem_of_mem_take hqv)) with ⟨-, h⟩ | ⟨-, h⟩
    · exact absurd (e ▸ h) (sep.r_ck a ha pv hpv)
    · exact absurd (e ▸ h) (sep.r_sk a ha pv hpv)
  · rcases lastEvent_access hb with ⟨-, -, e, -⟩ | ⟨-, -, h, -⟩
    · exact absurd e (sep.r_flag a ha pv hpv)
    · exact absurd h (sep.r_sk a ha pv hpv)
  · exact absurd e (sep.r_flag a ha pv hpv)
  · exact absurd (e ▸ List.mem_map_of_mem hqv) (sep.r_ck a ha pv hpv)
  · obtain ⟨rfl, rfl⟩ := sep.r_inj a ha b hb pv hpv qv (List.mem_of_mem_take hqv) e
    exact hqv
  · rcases complete_access (sh.isPut_of_delivered hd) hb with ⟨-, h, -⟩ | ⟨-, -, h, -⟩ | ⟨-, e, -⟩
    · exact absurd h (sep.r_ck a ha pv hpv)
    · exact absurd h (sep.r_sk a ha pv hpv)
    · exact absurd e (sep.r_flag a ha pv hpv)

/-! ### Steps -/

structure Ctx {P : Type} (f : OneShotFlag) (l : Launch P) (s : DistState)
    (enc : Agent → List Instr → P) : Prop where
  valid : f.Valid l s
  sep : f.Sep
  start : ∀ a, l.start a = (f.body a).map (enc a)
  prog : ∀ a entry, f.body a = some entry → ∀ code, Suffix entry code →
    (l.program a).segment (enc a code) = idleSegment a ∧
    ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code

def weight : List Instr → Nat
  | [] => 0
  | .emit .. :: r => 1 + weight r
  | .copy .. :: r => 2 + weight r

def cost (f : OneShotFlag) (st : St) (a : Agent) : Nat :=
  2 * weight (f.codeOf st a) + (if st.ph a = .ready then 1 else 0)

def bit (f : OneShotFlag) (st : St) : Nat := if (f.isPut && !st.delivered) = true then 1 else 0

def measure (f : OneShotFlag) (st : St) : Nat :=
  f.cost st f.writer + (f.readers.map (f.cost st)).sum + f.bit st

theorem sum_lt {L : List Agent} (nd : L.Nodup) {a : Agent} (ha : a ∈ L) {g g' : Agent → Nat}
    (lt : g' a < g a) (eq : ∀ b, b ≠ a → g' b = g b) : (L.map g').sum < (L.map g).sum := by
  induction L with
  | nil => cases ha
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [List.nodup_cons] at nd
    by_cases e : x = a
    · subst e
      have : (xs.map g').sum = (xs.map g).sum :=
        congrArg List.sum (List.map_congr_left (fun b hb => eq b (fun h => nd.1 (h ▸ hb))))
      omega
    · have := ih nd.2 ((List.mem_cons.mp ha).resolve_left (Ne.symm e))
      have := eq x e
      omega

theorem measure_lt {f : OneShotFlag} {st st' : St} (one : f.writer ∉ f.readers)
    (ur : f.readers.Nodup) {a : Agent} (part : a = f.writer ∨ a ∈ f.readers)
    (lt : f.cost st' a < f.cost st a) (same : ∀ b, b ≠ a → f.cost st' b = f.cost st b)
    (bit : f.bit st' ≤ f.bit st) : f.measure st' < f.measure st := by
  unfold measure
  rcases part with rfl | ha
  · have : (f.readers.map (f.cost st')).sum = (f.readers.map (f.cost st)).sum :=
      congrArg List.sum (List.map_congr_left fun b hb => same b (fun e => one (e ▸ hb)))
    omega
  · have h1 := same f.writer (fun e => one (e ▸ ha))
    have h2 := sum_lt ur ha lt same
    omega

theorem perm_snoc_mid {α : Type} (A R : List α) (x : α) :
    (A ++ [x] ++ R).Perm (A ++ R ++ [x]) := by
  simpa [List.append_assoc] using (List.perm_append_comm (l₁ := [x]) (l₂ := R)).append_left A

theorem cursor_not_ready {P : Type} (a : Agent) (e : List Instr → P) (code : List Instr) (pc : P) :
    (nextAction a e code).cursor ≠ some (.ready pc) := by
  cases code with
  | nil => simp [nextAction, Next.cursor]
  | cons i r => cases i <;> simp [nextAction, Next.cursor]

theorem cur_update {P : Type} {f : OneShotFlag} {enc : Agent → List Instr → P} {c : Config P}
    {st st' : St} {a : Agent} {pc' : Option (Cursor P)}
    (old : ∀ b, CurAt (enc b) b (f.codeOf st b) (st.ph b) (c.pc b))
    (same : ∀ b, b ≠ a → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b)
    (new : CurAt (enc a) a (f.codeOf st' a) (st'.ph a) pc') :
    ∀ b, CurAt (enc b) b (f.codeOf st' b) (st'.ph b) (Function.update c.pc a pc' b) := by
  intro b
  by_cases e : b = a
  · subst e; simpa using new
  · rw [Function.update_of_ne e, (same b e).1, (same b e).2]; exact old b

theorem segment_no_access {a : Agent} {p : Addr} {k : AccessKind} {m : Mode} :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

theorem part_of {f : OneShotFlag} {a : Agent} {entry : List Instr} (h : f.body a = some entry) :
    a = f.writer ∨ a ∈ f.readers := by
  by_contra hn
  simp only [not_or] at hn
  rw [body_other f hn.1 hn.2] at h; cases h

theorem body_some {f : OneShotFlag} {a : Agent} (h : a = f.writer ∨ a ∈ f.readers) :
    ∃ entry, f.body a = some entry := by
  unfold body
  rcases h with rfl | h
  · simp
  · split
    · exact ⟨_, rfl⟩
    · simp [h]

theorem fire_emit {P : Type} {l : Launch P} {c : Config P} {a : Agent} {e : List Instr → P}
    {ev : Event} {d : AccessValue} {r : List Instr} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → P} {final : Machine} {values : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting h t k)) (hc : c.pc a = (nextAction a e (.emit ev d :: r)).cursor)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    ∃ mem pend v, Fire l c.toMachine ⟨a, ev, d⟩ mem pend v ∧
      ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config P) =
        { mem := mem, history := c.history ++ [.issued a ⟨a, ev, d⟩], pending := pend,
          pc := Function.update c.pc a (some (.ready (e r))) } := by
  rw [hc] at atPC
  simp only [nextAction, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
  obtain ⟨rfl, rfl, rfl⟩ := atPC
  cases events with
  | cons _ _ _ fire rest =>
    cases rest
    exact ⟨_, _, _, fire, rfl⟩

theorem fire_copy {P : Type} {l : Launch P} {c : Config P} {a : Agent} {e : List Instr → P}
    {src dst : Addr} {r : List Instr} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → P} {final : Machine} {values : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting h t k)) (hc : c.pc a = (nextAction a e (.copy src dst :: r)).cursor)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config P) =
      { mem := c.mem, history := c.history ++ [.issued a (loadEm a src)], pending := c.pending,
        pc := Function.update c.pc a (some (.ready (e (store dst (c.mem.cell src) :: r)))) } := by
  rw [hc] at atPC
  simp only [nextAction, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
  obtain ⟨rfl, rfl, rfl⟩ := atPC
  cases events with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    rfl

theorem trace_snoc {P : Type} (c : Config P) (x : Occurrence) (mem : DistState) (pend : List Outstanding)
    (pc : Agent → Option (Cursor P)) :
    Machine.trace ({ mem := mem, history := c.history ++ [x], pending := pend, pc := pc } : Config P).toMachine =
      c.trace ++ x.event?.toList := by
  simp only [Machine.trace, List.filterMap_append]
  cases h : x.event? <;> simp [h]

theorem Allowed.mono {f : OneShotFlag} {st st' : St} {x : Occurrence} (al : f.Allowed st x)
    (wk : st.wk ≤ st'.wk) (wl : st.wlast = true → st'.wlast = true)
    (rw : ∀ a, st.rw a = true → st'.rw a = true) (rk : ∀ a, st.rk a ≤ st'.rk a)
    (dl : st.delivered = true → st'.delivered = true) : f.Allowed st' x := by
  cases x with
  | segment => exact al
  | issued a e =>
    rcases al with ⟨h1, ⟨pv, hpv, h2⟩ | ⟨h3, h4⟩⟩ | ⟨h1, h2, h3⟩
    · exact Or.inl ⟨h1, Or.inl ⟨pv, mem_take_mono wk hpv, h2⟩⟩
    · exact Or.inl ⟨h1, Or.inr ⟨wl h3, h4⟩⟩
    · refine Or.inr ⟨h1, rw a h2, ?_⟩
      rcases h3 with h | h | ⟨pv, hpv, h⟩
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr ⟨pv, mem_take_mono (rk a) hpv, h⟩)
  | delivered a t i => exact ⟨al.1, al.2.1, dl al.2.2⟩

theorem Shape.flag_direct {f : OneShotFlag} {st : St} (sh : f.Shape st) (hp : f.isPut = false)
    (hl : st.wlast = false) : f.flagWritten st = false := by
  cases hd : st.delivered
  · simp [flagWritten, hl, hd]
  · rw [sh.isPut_of_delivered hd] at hp; cases hp

theorem seg_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {a : Agent} {pc : P} {seg : Segment} {mem : DistState}
    (atPC : c.pc a = some (.ready pc)) (code : seg = (l.program a).segment pc)
    (success : seg.run c.mem = some mem) :
    ∃ st', Inv f l s enc { c with
        mem := mem,
        history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)],
        pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) } st' ∧
      f.measure st' < f.measure st := by
  have hc := I.cur a
  obtain ⟨entry, hb⟩ : ∃ entry, f.body a = some entry := by
    cases hb : f.body a with
    | none =>
      have := I.shape.nonpart a hb
      rw [this] at hc; simp only [CurAt] at hc; rw [hc.1] at atPC; cases atPC
    | some e => exact ⟨e, rfl⟩
  have hready : st.ph a = .ready := by
    cases hph : st.ph a with
    | ready => rfl
    | waiting =>
      rw [hph] at hc; simp only [CurAt] at hc
      exact absurd (atPC.symm.trans hc.2).symm (cursor_not_ready _ _ _ _)
    | done => rw [hph] at hc; simp only [CurAt] at hc; rw [hc.1] at atPC; cases atPC
  rw [hready] at hc; simp only [CurAt] at hc
  have hpc : pc = enc a (f.codeOf st a) := by
    have := atPC.symm.trans hc; simp only [Option.some.injEq, Cursor.ready.injEq] at this; exact this
  subst hpc; subst code
  obtain ⟨segEq, nextEq⟩ := X.prog a entry hb _ (I.suf a entry hb)
  rw [segEq] at success ⊢
  rw [nextEq]
  simp only [idleSegment, Option.some.injEq] at success
  subst success
  have hr : (idleSegment a).reads c.mem = ∅ := rfl
  have hw : (idleSegment a).writes c.mem = ∅ := rfl
  rw [hr, hw]
  let ph' : Ph := if f.codeOf st a = [] then .done else .waiting
  let st' : St := { st with ph := Function.update st.ph a ph' }
  have same : ∀ b, b ≠ a → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b :=
    fun b hne => ⟨rfl, Function.update_of_ne hne _ _⟩
  have hph' : ph' ≠ .ready := by simp only [ph']; split <;> simp
  refine ⟨st', ⟨?_, ?_, I.suf, I.mem, ?_, ?_, ?_, ?_, ?_, I.pendNil, ?_, ?_⟩, ?_⟩
  · refine { I.shape with nonpart := fun b hb' => ?_ }
    have hne : b ≠ a := fun e => by rw [e, hb] at hb'; cases hb'
    exact (same b hne).2.trans (I.shape.nonpart b hb')
  · refine cur_update I.cur same ?_
    show CurAt (enc a) a (f.codeOf st a) (Function.update st.ph a ph' a) _
    rw [Function.update_self]
    by_cases hcd : f.codeOf st a = []
    · simp only [ph', hcd, if_true, CurAt, nextAction, Next.cursor, and_self]
    · simp only [ph', hcd, if_false, CurAt]; exact ⟨hcd, by trivial⟩
  · intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact I.allowed x hx
    · rw [List.mem_singleton] at hx; subst hx; exact ⟨rfl, rfl⟩
  · exact I.noRace.snoc (fun _ _ _ _ _ _ _ _ _ ax _ _ => absurd ax segment_no_access)
  · exact fun h => (I.flagFact h).imp fun iF fa =>
      fa.snoc (fun _ _ ax _ => segment_no_access ax) (fun _ _ _ ax _ => absurd ax segment_no_access)
  · exact fun b hb => (I.waitFact b hb).imp fun iw wa =>
      wa.snoc (fun _ _ _ ax _ => absurd ax segment_no_access)
  · exact fun h => (I.initFact h).imp fun iI ⟨ia, pe⟩ =>
      ⟨ia.snoc (fun _ _ _ ax _ => absurd ax segment_no_access), pe⟩
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.append_nil] at this ⊢
    exact this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.append_nil] at this ⊢
    exact this
  · apply measure_lt X.valid.oneRole X.valid.uniqueReaders (part_of hb)
    · show 2 * weight (f.codeOf st a) + (if Function.update st.ph a ph' a = .ready then 1 else 0) <
        2 * weight (f.codeOf st a) + (if st.ph a = .ready then 1 else 0)
      rw [Function.update_self, if_neg hph', hready]; simp
    · intro b hne
      show 2 * weight (f.codeOf st b) + (if Function.update st.ph a ph' b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hne]; rfl
    · exact le_refl _

theorem codeOf_writer {f : OneShotFlag} (st : St) : f.codeOf st f.writer = f.wCode st := by
  simp [codeOf]

theorem codeOf_reader {f : OneShotFlag} (one : f.writer ∉ f.readers) (st : St) {a : Agent}
    (ha : a ∈ f.readers) : f.codeOf st a = f.rCode st a := by
  have : a ≠ f.writer := fun e => one (e ▸ ha)
  simp [codeOf, this, ha]

theorem writer_store_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) (hw : st.ph f.writer = .waiting) (hlast : st.wlast = false)
    {p : Addr} {v : MemCell} {rest : List (Addr × MemCell)}
    (hd : f.wStores.drop st.wk = (p, v) :: rest)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc f.writer = some (.waiting h t k))
    (hcur : c.pc f.writer = (nextAction f.writer (enc f.writer) (f.wCode st)).cursor)
    (events : FireGroup l f.writer c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc f.writer (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have hlt : st.wk < f.wStores.length := by
    have := congrArg List.length hd; simp at this; omega
  let st' : St := { st with wk := st.wk + 1, ph := Function.update st.ph f.writer .ready }
  have hcode : f.wCode st = .emit (.access .store p .plain) (.store v) :: f.wCode st' := by
    simp [wCode, st', hlast, hd, drop_succ_of_drop hd, store]
  rw [hcode] at hcur
  obtain ⟨mem, pend, val, fire, eq⟩ := fire_emit atPC hcur events
  rw [eq]
  cases fire
  have hpk : p ∈ f.wStores.map Prod.fst := by
    have : (p, v) ∈ f.wStores := by
      rw [← List.take_append_drop st.wk f.wStores, hd]; simp
    exact List.mem_map_of_mem (f := Prod.fst) this
  have fresh : ∀ pv ∈ f.wStores.take st.wk, pv.1 ≠ p := fun pv hpv =>
    not_mem_take_of_drop (wStores_nodup sep) hd hpv
  have same : ∀ b, b ≠ f.writer → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b := by
    intro b hne
    refine ⟨?_, Function.update_of_ne hne _ _⟩
    simp only [codeOf, if_neg hne]; rfl
  have hacc : ∀ q k m, (Occurrence.issued f.writer ⟨f.writer, .access .store p .plain, .store v⟩).access q k m →
      q = p ∧ k = .store ∧ m = .plain := by
    intro q k m ax
    simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    exact ⟨ax.2.1, ax.1, ax.2.2⟩
  -- the new store is the first access of its cell
  have first : ∀ y ∈ c.history, ∀ k m, ¬ y.access p k m := by
    intro y hy k m acc
    have al := I.allowed y hy
    rcases f.wStores_keys p hpk with ⟨hp, hc⟩ | ⟨hp, hs⟩
    · rcases chunk_access I.shape sep al acc hc with ⟨-, pv, hpv, -, e⟩ | ⟨hd', -⟩ | ⟨b, hb, -, -⟩
      · exact fresh pv hpv e.symm
      · rw [I.shape.isPut_of_delivered hd'] at hp; cases hp
      · have := I.shape.rdr b hb; rw [I.shape.flag_direct hp hlast] at this; exact absurd this.2 (by simp)
    · rcases staged_access I.shape sep al acc hs with ⟨pv, hpv, -, e⟩ | ⟨hl, -⟩ | ⟨hd', -⟩
      · exact fresh pv hpv e.symm
      · rw [hlast] at hl; cases hl
      · have := I.shape.delivInit hd'; simp [initiated, hlast] at this
  have noChunk : f.flagWritten st = true → p ∉ f.chunk.map Prod.fst := by
    intro h hc
    rcases f.wStores_keys p hpk with ⟨hp, -⟩ | ⟨-, hs⟩
    · rw [I.shape.flag_direct hp hlast] at h; cases h
    · exact sep.sk_ck p hs hc
  have pflag : p ≠ f.flag := flag_not_wStores sep (List.mem_of_mem_take (by
    rw [take_succ_of_drop hd]; simp : (p, v) ∈ f.wStores.take (st.wk + 1)))
  refine ⟨st', ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, I.pendNil, ?_, ?_⟩, ?_⟩
  · refine { I.shape with nonpart := fun b hb' => ?_, wkLe := hlt, wlastFull := fun h => ?_ }
    · have hne : b ≠ f.writer := fun e => by rw [e, body_writer] at hb'; cases hb'
      exact (same b hne).2.trans (I.shape.nonpart b hb')
    · simp [st', hlast] at h
  · refine cur_update I.cur same ?_
    show CurAt (enc f.writer) f.writer (f.codeOf st' f.writer) (Function.update st.ph f.writer .ready f.writer) _
    rw [Function.update_self, codeOf_writer]; rfl
  · intro b entry hb'
    by_cases e : b = f.writer
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_writer, hcode] at this
      rw [codeOf_writer]; exact .emit this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · obtain ⟨log, hm, hp⟩ := I.mem
    refine ⟨log ++ [(p, v)], ?_, ?_⟩
    · show l.cells.put c.mem p v = _
      rw [List.foldl_append, ← hm]; rfl
    · have ex : f.expected st' = f.wStores.take st.wk ++ [(p, v)] ++
          ((if st.wlast && !f.isPut then [(f.flag, one)] else []) ++
           ((if st.delivered then f.chunk ++ [(f.flag, one)] else []) ++
            f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)))) := by
        simp only [expected, st', take_succ_of_drop hd, List.append_assoc]
      rw [ex]
      refine (hp.append_right _).trans ?_
      have := (perm_snoc_mid (f.wStores.take st.wk) ((if st.wlast && !f.isPut then [(f.flag, one)] else []) ++
           ((if st.delivered then f.chunk ++ [(f.flag, one)] else []) ++
            f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)))) (p, v)).symm
      simpa only [expected, List.append_assoc] using this
  · intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact (I.allowed x hx).mono (by simp [st']) (fun h => h) (fun _ h => h) (fun _ => le_refl _) (fun h => h)
    · rw [List.mem_singleton] at hx; subst hx
      exact Or.inl ⟨rfl, Or.inl ⟨(p, v), by rw [take_succ_of_drop hd]; simp, rfl⟩⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax _ _ => ?_)
    obtain ⟨rfl, -, -⟩ := hacc q k' m' ax
    exact absurd ay (first y (List.mem_of_getElem? hy) k m)
  · intro h
    obtain ⟨iF, fa⟩ := I.flagFact h
    refine ⟨iF, fa.snoc (fun k m ax _ => pflag (hacc _ k m ax).1.symm) (fun q k m ax _ => ?_)⟩
    obtain ⟨rfl, -, -⟩ := hacc q k m ax
    exact noChunk h
  · intro b hb
    obtain ⟨iw, wa⟩ := I.waitFact b hb
    refine ⟨iw, wa.snoc (fun q k m ax _ => ?_)⟩
    obtain ⟨rfl, -, -⟩ := hacc q k m ax
    exact noChunk (I.shape.rdr b hb).2
  · intro h; simp [initiated, st', hlast] at h
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · apply measure_lt X.valid.oneRole X.valid.uniqueReaders (Or.inl rfl)
    · show 2 * weight (f.codeOf st' f.writer) + (if Function.update st.ph f.writer .ready f.writer = .ready then 1 else 0) <
        2 * weight (f.codeOf st f.writer) + (if st.ph f.writer = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_writer, codeOf_writer, hcode]
      simp [weight]; omega
    · intro b hne
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph f.writer .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hne, (same b hne).1]; rfl
    · exact le_refl _

/-! ### Cell contents -/

theorem expected_sublist {f : OneShotFlag} {st : St} (sh : f.Shape st) :
    List.Sublist (f.expected st) f.sequentialWrites := by
  have hD : List.Sublist (f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)))
      (f.readers.flatMap f.receipts) :=
    List.Sublist.flatMap_right _ (fun a _ => List.take_sublist _ _)
  unfold expected sequentialWrites
  cases hp : f.isPut
  · have hd : st.delivered = false := by
      cases h : st.delivered
      · rfl
      · rw [sh.isPut_of_delivered h] at hp; cases hp
    rw [wStores_direct hp, staged_direct hp, hd]
    simp only [Bool.not_false, Bool.and_true, List.nil_append, Bool.false_eq_true, if_false,
      List.append_nil]
    refine List.Sublist.append (List.Sublist.append (List.take_sublist _ _) ?_) hD
    split
    · exact List.Sublist.refl _
    · exact List.nil_sublist _
  · rw [wStores_put hp]
    simp only [Bool.not_true, Bool.and_false, Bool.false_eq_true, if_false, List.append_nil]
    refine List.Sublist.append ?_ hD
    rw [List.append_assoc]
    refine List.Sublist.append (List.take_sublist _ _) ?_
    split
    · exact List.Sublist.refl _
    · exact List.nil_sublist _

theorem expected_nodup {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState} {st : St}
    (sh : f.Shape st) (valid : f.Valid l s) : ((f.expected st).map Prod.fst).Nodup :=
  ((expected_sublist sh).map Prod.fst).nodup valid.separate

theorem Inv.cell_in {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    (valid : f.Valid l s) {e : Addr × MemCell} (he : e ∈ f.expected st) : c.mem.cell e.1 = e.2 := by
  obtain ⟨log, hm, hp⟩ := I.mem
  have nd := expected_nodup I.shape valid
  rw [hm]
  exact cell_foldl_mem _ log s ((hp.map Prod.fst).nodup_iff.mpr nd) e (hp.mem_iff.mpr he)

theorem Inv.cell_out {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    {q : Addr} (hq : q ∉ (f.expected st).map Prod.fst) : c.mem.cell q = s.cell q := by
  obtain ⟨log, hm, hp⟩ := I.mem
  rw [hm]
  exact cell_foldl_out _ log s q (fun h => hq ((hp.map Prod.fst).mem_iff.mp h))

theorem Inv.flag_cell {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    (X : f.Valid l s) (sep : f.Sep) :
    c.mem.cell f.flag = if f.flagWritten st then one else .of .nat 0 := by
  cases hf : f.flagWritten st
  · rw [if_neg (by simp), ← X.initiallyClear]
    apply I.cell_out
    intro hm
    obtain ⟨e, he, hef⟩ := List.mem_map.mp hm
    simp only [expected, List.mem_append] at he
    have hD := (Bool.or_eq_false_iff.mp hf)
    rcases he with ((h | h) | h) | h
    · exact flag_not_wStores sep (List.mem_of_mem_take h) hef
    · rw [hD.1] at h; cases h
    · rw [hD.2] at h; cases h
    · obtain ⟨a, ha, h⟩ := List.mem_flatMap.mp h
      rw [receipts_eq] at h
      obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp (List.mem_of_mem_take h)
      exact sep.r_flag a ha pv hpv hef
  · rw [if_pos rfl]
    apply I.cell_in X (e := (f.flag, one))
    simp only [expected, List.mem_append]
    rcases Bool.or_eq_true_iff.mp hf with h | h
    · exact Or.inl (Or.inl (Or.inr (by rw [h]; simp)))
    · exact Or.inl (Or.inr (by rw [h]; simp))

theorem Inv.chunk_cell {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    (X : f.Valid l s) (hf : f.flagWritten st = true) {pv : Addr × MemCell} (hpv : pv ∈ f.chunk) :
    c.mem.cell pv.1 = pv.2 := by
  apply I.cell_in X
  simp only [expected, List.mem_append]
  rcases Bool.or_eq_true_iff.mp hf with h | h
  · have hp : f.isPut = false := by simpa using (Bool.and_eq_true_iff.mp h).2
    refine Or.inl (Or.inl (Or.inl ?_))
    rw [I.shape.wlastFull (Bool.and_eq_true_iff.mp h).1, List.take_length, wStores_direct hp]
    exact hpv
  · exact Or.inl (Or.inr (by rw [h]; simp [hpv]))

theorem Inv.staged_cell {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    (X : f.Valid l s) (hp : f.isPut = true) (hw : st.wk = f.wStores.length)
    {pv : Addr × MemCell} (hpv : pv ∈ f.staged) : c.mem.cell pv.1 = pv.2 := by
  apply I.cell_in X
  simp only [expected, List.mem_append]
  refine Or.inl (Or.inl (Or.inl ?_))
  rw [hw, List.take_length, wStores_put hp]; exact hpv

/-- No event touches the flag before it is written. -/
theorem flag_untouched {f : OneShotFlag} {st : St} (sh : f.Shape st) (sep : f.Sep)
    (hf : f.flagWritten st = false) {y : Occurrence} {k : AccessKind} {m : Mode}
    (al : f.Allowed st y) (acc : y.access f.flag k m) : False := by
  rcases access_cases f al acc with ⟨pv, hpv, -, e, -⟩ | ⟨hw, -, ha⟩ | ⟨a, -, hrw, -⟩ | ⟨hd, -⟩
  · exact flag_not_wStores sep (List.mem_of_mem_take hpv) e.symm
  · rcases lastEvent_access ha with ⟨hp, -⟩ | ⟨-, -, h, -⟩
    · simp [flagWritten, hw, hp] at hf
    · exact sep.flag_sk h
  · rw [sh.not_rw hf a] at hrw; cases hrw
  · simp [flagWritten, hd] at hf

theorem atomicFor_of_pairs {reach : ShmemReach} {p : Addr} {a b : Agent} {m m' : Mode}
    (h : Mode.Pairs reach p a b m m') : Mode.AtomicFor a b m m' := by
  cases m <;> cases m' <;> simp_all [Mode.Pairs, Mode.AtomicFor]

theorem perm_mid {α : Type} (A X R : List α) : (A ++ X ++ R).Perm (A ++ R ++ X) := by
  simpa [List.append_assoc] using (List.perm_append_comm (l₁ := X) (l₂ := R)).append_left A

theorem flatMap_update_perm {α β : Type} {L : List α} (nd : L.Nodup) {a : α} (ha : a ∈ L)
    {g g' : α → List β} {x : β} (hx : g' a = g a ++ [x]) (eq : ∀ b, b ≠ a → g' b = g b) :
    (L.flatMap g').Perm (L.flatMap g ++ [x]) := by
  induction L with
  | nil => cases ha
  | cons y ys ih =>
    rw [List.nodup_cons] at nd
    simp only [List.flatMap_cons, List.append_assoc]
    by_cases e : y = a
    · subst e
      have : ys.flatMap g' = ys.flatMap g :=
        List.flatMap_congr (fun b hb => eq b (fun h => nd.1 (h ▸ hb)))
      rw [hx, this, List.append_assoc]
      exact List.Perm.append_left _ List.perm_append_comm
    · rw [eq y e]
      exact (ih nd.2 ((List.mem_cons.mp ha).resolve_left (Ne.symm e))).append_left _

theorem writer_signal_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) (hw : st.ph f.writer = .waiting) (hlast : st.wlast = false)
    (hp : f.isPut = false) (hwk : st.wk = f.wStores.length)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc f.writer = some (.waiting h t k))
    (hcur : c.pc f.writer = (nextAction f.writer (enc f.writer) (f.wCode st)).cursor)
    (events : FireGroup l f.writer c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc f.writer (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have hdl : st.delivered = false := by
    cases hd : st.delivered
    · rfl
    · rw [I.shape.isPut_of_delivered hd] at hp; cases hp
  have hfw : f.flagWritten st = false := I.shape.flag_direct hp hlast
  let st' : St := { st with wlast := true, ph := Function.update st.ph f.writer .ready }
  have hcode : f.wCode st = [.emit (.bump ⟨.word f.flag, .set, 1, f.release⟩) .noValue] ++ f.wCode st' := by
    simp [wCode, st', hlast, hwk, lastEvent_direct hp]
  rw [hcode] at hcur
  obtain ⟨mem, pend, val, fire, eq⟩ := fire_emit atPC hcur events
  rw [eq]
  cases fire with
  | bump _ _ old _ =>
  have same : ∀ b, b ≠ f.writer → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b := by
    intro b hne
    refine ⟨?_, Function.update_of_ne hne _ _⟩
    simp only [codeOf, if_neg hne]; rfl
  let x : Occurrence := .issued f.writer ⟨f.writer, .bump ⟨.word f.flag, .set, 1, f.release⟩, .noValue⟩
  have hacc : ∀ q k m, x.access q k m → q = f.flag ∧ k = .store ∧ m = f.release := by
    intro q k m ax
    simp only [x, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind,
      List.mem_singleton, Prod.mk.injEq] at ax
    exact ⟨ax.2.1, ax.1, ax.2.2⟩
  refine ⟨st', ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · refine { I.shape with
      nonpart := fun b hb' => ?_, wlastFull := fun _ => hwk,
      rdr := fun b hb => ⟨(I.shape.rdr b hb).1, by simp [flagWritten, st', hp]⟩,
      delivInit := fun h => by simp [st', hdl] at h }
    have hne : b ≠ f.writer := fun e => by rw [e, body_writer] at hb'; cases hb'
    exact (same b hne).2.trans (I.shape.nonpart b hb')
  · refine cur_update I.cur same ?_
    show CurAt (enc f.writer) f.writer (f.codeOf st' f.writer) (Function.update st.ph f.writer .ready f.writer) _
    rw [Function.update_self, codeOf_writer]; rfl
  · intro b entry hb'
    by_cases e : b = f.writer
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_writer, hcode] at this
      rw [codeOf_writer]; exact .emit this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · obtain ⟨log, hm, hperm⟩ := I.mem
    refine ⟨log ++ [(f.flag, one)], ?_, ?_⟩
    · rw [List.foldl_append, ← hm]; simp [bumpMem, SignalOp.apply, one]
    · refine (hperm.append_right _).trans ?_
      have := (perm_mid (f.wStores.take st.wk) [(f.flag, one)]
        ((if st.delivered then f.chunk ++ [(f.flag, one)] else []) ++
          f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)))).symm
      simpa [expected, st', hlast, hp, List.append_assoc] using this
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) (fun _ => rfl) (fun _ h => h) (fun _ => le_refl _) (fun h => h)
    · rw [List.mem_singleton] at hy; subst hy
      exact Or.inl ⟨rfl, Or.inr ⟨rfl, by rw [lastEvent_direct hp]⟩⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax _ _ => ?_)
    obtain ⟨rfl, -, -⟩ := hacc q k' m' ax
    exact (flag_untouched I.shape sep hfw (I.allowed y (List.mem_of_getElem? hy)) ay).elim
  · intro _
    refine ⟨c.history.length, x, _, List.getElem?_concat_length, rfl, rfl, ?_, ?_⟩
    · intro i y k m hy ay _
      rcases snoc_cases hy with ⟨_, hy⟩ | ⟨e, -⟩
      · exact (flag_untouched I.shape sep hfw (I.allowed y (List.mem_of_getElem? hy)) ay).elim
      · exact e
    · intro i y q k m hy ay w hq
      rcases snoc_cases hy with ⟨lt, hy⟩ | ⟨e, -⟩
      · right
        rcases chunk_access I.shape sep (I.allowed y (List.mem_of_getElem? hy)) ay hq with
          ⟨-, pv, -, rfl, -⟩ | ⟨hd', -⟩ | ⟨-, -, -, rfl⟩
        · exact .po lt (by rw [getElem?_snoc_lt lt]; exact hy) List.getElem?_concat_length rfl rfl
        · rw [hdl] at hd'; cases hd'
        · simp [AccessKind.writes] at w
      · exact Or.inl e
  · intro b hb
    have := (I.shape.rdr b hb).2; rw [hfw] at this; cases this
  · intro h; simp [initiated, st', hp] at h
  · intro _; exact I.pendNil (by simp [initiated, hp])
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [initiated, st', hp] using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · apply measure_lt X.valid.oneRole X.valid.uniqueReaders (Or.inl rfl)
    · show 2 * weight (f.codeOf st' f.writer) + (if Function.update st.ph f.writer .ready f.writer = .ready then 1 else 0) <
        2 * weight (f.codeOf st f.writer) + (if st.ph f.writer = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_writer, codeOf_writer, hcode]
      simp [weight] <;> omega
    · intro b hne
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph f.writer .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hne, (same b hne).1]; rfl
    · exact le_refl _

theorem writer_initiate_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) (hw : st.ph f.writer = .waiting) (hlast : st.wlast = false)
    (hp : f.isPut = true) (hwk : st.wk = f.wStores.length)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc f.writer = some (.waiting h t k))
    (hcur : c.pc f.writer = (nextAction f.writer (enc f.writer) (f.wCode st)).cursor)
    (events : FireGroup l f.writer c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc f.writer (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have hdl : st.delivered = false := by
    cases hd : st.delivered
    · rfl
    · have := I.shape.delivInit hd; simp [initiated, hlast] at this
  have hpend : c.pending = [] := I.pendNil (by simp [initiated, hlast])
  let st' : St := { st with wlast := true, ph := Function.update st.ph f.writer .ready }
  have hcode : f.wCode st = [.emit (.initiate f.transfer) .noValue] ++ f.wCode st' := by
    simp [wCode, st', hlast, hwk, lastEvent_put hp]
  rw [hcode] at hcur
  obtain ⟨mem, pend, val, fire, eq⟩ := fire_emit atPC hcur events
  rw [eq]
  cases fire with
  | initiate _ _ sizes =>
  have same : ∀ b, b ≠ f.writer → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b := by
    intro b hne
    refine ⟨?_, Function.update_of_ne hne _ _⟩
    simp only [codeOf, if_neg hne]; rfl
  obtain ⟨tsrc, tdst, tcomp⟩ := transfer_put hp
  let x : Occurrence := .issued f.writer ⟨f.writer, .initiate f.transfer, .noValue⟩
  have hacc : ∀ q k m, x.access q k m → q ∈ f.staged.map Prod.fst ∧ k = .load ∧ m = .plain := by
    intro q k m ax
    simp only [x, Occurrence.access, Event.accesses] at ax
    split at ax
    · cases ax
    · rw [tsrc] at ax
      obtain ⟨q', hq', e⟩ := List.mem_map.mp ax
      simp only [Prod.mk.injEq] at e
      obtain ⟨rfl, rfl, rfl⟩ := e
      exact ⟨hq', rfl, rfl⟩
  have nw : ∀ q k m, x.access q k m → k.writes = true → False := by
    intro q k m ax w
    obtain ⟨-, rfl, -⟩ := hacc q k m ax
    simp [AccessKind.writes] at w
  have hvals : (if f.transfer.nbi then none else some (f.transfer.src.map c.mem.cell)) = f.values := by
    unfold OneShotFlag.values
    split
    · rfl
    · congr 1
      rw [tsrc, List.map_map]
      exact List.map_congr_left (fun pv hpv => I.staged_cell X.valid hp hwk hpv)
  have hfw : f.flagWritten st' = f.flagWritten st := by simp [flagWritten, st', hp, hlast]
  refine ⟨st', ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · refine { I.shape with
      nonpart := fun b hb' => ?_, wlastFull := fun _ => hwk,
      rdr := fun b hb => ⟨(I.shape.rdr b hb).1, hfw ▸ (I.shape.rdr b hb).2⟩,
      delivInit := fun h => by simp [st', hdl] at h }
    have hne : b ≠ f.writer := fun e => by rw [e, body_writer] at hb'; cases hb'
    exact (same b hne).2.trans (I.shape.nonpart b hb')
  · refine cur_update I.cur same ?_
    show CurAt (enc f.writer) f.writer (f.codeOf st' f.writer) (Function.update st.ph f.writer .ready f.writer) _
    rw [Function.update_self, codeOf_writer]; rfl
  · intro b entry hb'
    by_cases e : b = f.writer
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_writer, hcode] at this
      rw [codeOf_writer]; exact .emit this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · obtain ⟨log, hm, hperm⟩ := I.mem
    exact ⟨log, hm, by simpa [expected, st', hp, hlast] using hperm⟩
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) (fun _ => rfl) (fun _ h => h) (fun _ => le_refl _) (fun h => h)
    · rw [List.mem_singleton] at hy; subst hy
      exact Or.inl ⟨rfl, Or.inr ⟨rfl, by rw [lastEvent_put hp]⟩⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax w _ => ?_)
    obtain ⟨hq, rfl, -⟩ := hacc q k' m' ax
    have hi := (List.getElem?_eq_some_iff.mp hy).1
    rcases staged_access I.shape sep (I.allowed y (List.mem_of_getElem? hy)) ay hq with
      ⟨pv, -, rfl, -⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
    · exact .po hi (by rw [getElem?_snoc_lt hi]; exact hy) List.getElem?_concat_length rfl rfl
    · simp [AccessKind.writes] at w
    · simp [AccessKind.writes] at w
  · intro hf
    obtain ⟨iF, fa⟩ := I.flagFact (hfw ▸ hf)
    exact ⟨iF, fa.snoc (fun k m ax w => nw _ k m ax w) (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro b hb
    obtain ⟨iw, wa⟩ := I.waitFact b hb
    exact ⟨iw, wa.snoc (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro _
    refine ⟨c.history.length, ⟨x, List.getElem?_concat_length, rfl, rfl, ?_⟩, fun _ => ?_⟩
    · intro i y q k m hy ay w hq
      rcases snoc_cases hy with ⟨lt, hy⟩ | ⟨-, rfl⟩
      · rcases staged_access I.shape sep (I.allowed y (List.mem_of_getElem? hy)) ay hq with
          ⟨pv, -, rfl, -⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
        · exact .po lt (by rw [getElem?_snoc_lt lt]; exact hy) List.getElem?_concat_length rfl rfl
        · simp [AccessKind.writes] at w
        · simp [AccessKind.writes] at w
      · exact (nw q k m ay w).elim
    · show _ :: c.pending = _
      rw [hpend, hvals]
  · intro h; simp [initiated, st', hp, hdl] at h
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    by_cases e : t = f.transfer
    · subst e; simp [initiated, st', hp, hlast] at this ⊢; exact this
    · simp [initiated, st', hp, hlast, e, Ne.symm e] at this ⊢; exact this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · apply measure_lt X.valid.oneRole X.valid.uniqueReaders (Or.inl rfl)
    · show 2 * weight (f.codeOf st' f.writer) + (if Function.update st.ph f.writer .ready f.writer = .ready then 1 else 0) <
        2 * weight (f.codeOf st f.writer) + (if st.ph f.writer = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_writer, codeOf_writer, hcode]
      simp [weight] <;> omega
    · intro b hne
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph f.writer .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hne, (same b hne).1]; rfl
    · exact le_refl _

theorem codeOf_reader_update {f : OneShotFlag} (st st' : St) {a b : Agent} (hne : b ≠ a)
    (hw : st'.wk = st.wk) (hl : st'.wlast = st.wlast)
    (hrw : st'.rw b = st.rw b) (hrk : st'.rk b = st.rk b) (hm : st'.rmid b = st.rmid b) :
    f.codeOf st' b = f.codeOf st b := by
  simp only [codeOf, wCode, rCode, hw, hl, hrw, hrk, hm]

theorem reader_wait_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {a : Agent} (ha : a ∈ f.readers) (hw : st.ph a = .waiting)
    (hrw : st.rw a = false)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting h t k))
    (hcur : c.pc a = (nextAction a (enc a) (f.rCode st a)).cursor)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc a (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have one := X.valid.oneRole
  have hne : a ≠ f.writer := fun e => one (e ▸ ha)
  obtain ⟨hrk0, hmid0⟩ := I.shape.fresh a hrw
  let st' : St := { st with rw := Function.update st.rw a true, ph := Function.update st.ph a .ready }
  have hcode : f.rCode st a = [.emit (.wait (.word f.flag) .eq 1 f.acquire) .noValue] ++ f.rCode st' a := by
    simp [rCode, st', hrw, hrk0, hmid0, readerCode, wait]
  rw [hcode] at hcur
  obtain ⟨mem, pend, val, fire, eq⟩ := fire_emit atPC hcur events
  rw [eq]
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
  -- the wait passed, so the flag is written
  have hfw : f.flagWritten st = true := by
    cases hf : f.flagWritten st
    · have := I.flag_cell X.valid sep
      simp only [hf, Bool.false_eq_true, if_false] at this
      change (c.mem.cell f.flag).readAs .nat = some old at read
      rw [this] at read
      simp only [MemCell.readAs_of_same, Option.some.injEq] at read
      subst read; simp [Cmp.holds] at enabled
    · rfl
  have same : ∀ b, b ≠ a → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b :=
    fun b hb => ⟨codeOf_reader_update st st' hb rfl rfl (Function.update_of_ne hb _ _) rfl rfl,
      Function.update_of_ne hb _ _⟩
  let x : Occurrence := .issued a (f.waitEm a)
  have hacc : ∀ q k m, x.access q k m → q = f.flag ∧ k = .load ∧ m = f.acquire := by
    intro q k m ax
    simp only [x, waitEm, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    exact ⟨ax.2.1, ax.1, ax.2.2⟩
  have nw : ∀ q k m, x.access q k m → k.writes = true → False := by
    intro q k m ax w
    obtain ⟨-, rfl, -⟩ := hacc q k m ax
    simp [AccessKind.writes] at w
  obtain ⟨pv0, hpv0⟩ := List.exists_mem_of_ne_nil _ X.valid.hasPayload
  have atomic : Mode.AtomicFor f.writer a f.release f.acquire :=
    atomicFor_of_pairs (X.valid.visible a ha pv0.1 (List.mem_map_of_mem hpv0))
  have hfw' : f.flagWritten st' = f.flagWritten st := rfl
  refine ⟨st', ⟨?_, ?_, ?_, I.mem, ?_, ?_, ?_, ?_, ?_, I.pendNil, ?_, ?_⟩, ?_⟩
  · refine { I.shape with
      nonpart := fun b hb' => ?_,
      rdr := fun b hb => ?_, rkLe := I.shape.rkLe, fresh := fun b hb => ?_ }
    · have hba : b ≠ a := fun e => by rw [e, body_reader f one ha] at hb'; cases hb'
      exact (same b hba).2.trans (I.shape.nonpart b hb')
    · by_cases e : b = a
      · subst e; exact ⟨ha, hfw⟩
      · exact I.shape.rdr b (by simpa [st', Function.update_of_ne e] using hb)
    · by_cases e : b = a
      · subst e; simp [st'] at hb
      · exact I.shape.fresh b (by simpa [st', Function.update_of_ne e] using hb)
  · refine cur_update I.cur same ?_
    show CurAt (enc a) a (f.codeOf st' a) (Function.update st.ph a .ready a) _
    rw [Function.update_self, codeOf_reader one st' ha]; rfl
  · intro b entry hb'
    by_cases e : b = a
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_reader one st ha, hcode] at this
      rw [codeOf_reader one st' ha]; exact .emit this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) id
        (fun b h => by
          show Function.update st.rw a true b = true
          by_cases e : b = a
          · subst e; simp
          · rw [Function.update_of_ne e]; exact h) (fun _ => le_refl _) id
    · rw [List.mem_singleton] at hy; subst hy
      exact Or.inr ⟨ha, by simp [st'], Or.inl rfl⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax w na => ?_)
    obtain ⟨rfl, rfl, rfl⟩ := hacc q k' m' ax
    have w' : k.writes = true := by simpa [AccessKind.writes] using w
    obtain ⟨own, rfl, -⟩ := flag_writer I.shape sep (I.allowed y (List.mem_of_getElem? hy)) ay w'
    rw [own] at na
    exact absurd atomic na
  · intro hf
    obtain ⟨iF, fa⟩ := I.flagFact hf
    exact ⟨iF, fa.snoc (fun k m ax w => nw _ k m ax w) (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro b hb
    by_cases e : b = a
    · subst e
      obtain ⟨iF, x0, ev, hx0, ex0, rel, uniq, before⟩ := I.flagFact hfw
      have hiF := (List.getElem?_eq_some_iff.mp hx0).1
      refine ⟨c.history.length, x, List.getElem?_concat_length, rfl, ?_⟩
      intro i y q k m hy ay w hq
      obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hq
      have sync : FHB l (c.history ++ [x]) pv.1 iF c.history.length := by
        refine .sync (by rw [getElem?_snoc_lt hiF]; exact hx0) List.getElem?_concat_length ex0 rfl rel
          ⟨hiF, fun j z lt1 lt2 hz => ?_, by simp [Counter.IsBarrier]⟩
          ⟨_, _, _, rel, rfl, X.valid.visible b ha pv.1 (List.mem_map_of_mem hpv)⟩
        rw [getElem?_snoc_lt lt2] at hz
        intro k' m' az wz
        exact absurd (uniq j z k' m' hz az wz) (Nat.ne_of_gt lt1)
      rcases snoc_cases hy with ⟨lt, hy⟩ | ⟨-, rfl⟩
      · rcases before i y pv.1 k m hy ay w hq with rfl | e
        · exact sync
        · exact (e.mono [x]).trans sync
      · exact (nw _ k m ay w).elim
    · obtain ⟨iw, wa⟩ := I.waitFact b (by simpa [st', Function.update_of_ne e] using hb)
      exact ⟨iw, wa.snoc (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro h
    obtain ⟨iI, ia, pe⟩ := I.initFact h
    exact ⟨iI, ia.snoc (fun q k m ax w => (nw q k m ax w).elim), pe⟩
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [x, waitEm] using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [x, waitEm] using this
  · apply measure_lt one X.valid.uniqueReaders (Or.inr ha)
    · show 2 * weight (f.codeOf st' a) + (if Function.update st.ph a .ready a = .ready then 1 else 0) <
        2 * weight (f.codeOf st a) + (if st.ph a = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_reader one st' ha, codeOf_reader one st ha, hcode]
      simp [weight] <;> omega
    · intro b hb
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph a .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hb, (same b hb).1]; rfl
    · exact le_refl _

theorem reader_load_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {a : Agent} (ha : a ∈ f.readers) (hw : st.ph a = .waiting)
    (hrw : st.rw a = true) (hmid : st.rmid a = false)
    {p : Addr} {v : MemCell} {rest : List (Addr × MemCell)}
    (hd : f.chunk.drop (st.rk a) = (p, v) :: rest)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting h t k))
    (hcur : c.pc a = (nextAction a (enc a) (f.rCode st a)).cursor)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc a (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have one := X.valid.oneRole
  have hfw := (I.shape.rdr a hrw).2
  have hpv : (p, v) ∈ f.chunk := by
    rw [← List.take_append_drop (st.rk a) f.chunk, hd]; simp
  let st' : St := { st with rmid := Function.update st.rmid a true, ph := Function.update st.ph a .ready }
  have hcode : f.rCode st a = .copy p (f.receipt a p) :: f.copies a rest := by
    simp [rCode, hrw, hmid, hd, copies]
  have hcode' : f.rCode st' a = store (f.receipt a p) v :: f.copies a rest := by
    simp [rCode, st', hrw, hd, midCode]
  rw [hcode] at hcur
  rw [fire_copy atPC hcur events]
  have hval : c.mem.cell p = v := I.chunk_cell X.valid hfw hpv
  rw [hval, ← hcode']
  have same : ∀ b, b ≠ a → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b :=
    fun b hb => ⟨codeOf_reader_update st st' hb rfl rfl rfl rfl (Function.update_of_ne hb _ _),
      Function.update_of_ne hb _ _⟩
  let x : Occurrence := .issued a (loadEm a p)
  have hacc : ∀ q k m, x.access q k m → q = p ∧ k = .load ∧ m = .plain := by
    intro q k m ax
    simp only [x, loadEm, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    exact ⟨ax.2.1, ax.1, ax.2.2⟩
  have nw : ∀ q k m, x.access q k m → k.writes = true → False := by
    intro q k m ax w
    obtain ⟨-, rfl, -⟩ := hacc q k m ax
    simp [AccessKind.writes] at w
  have hlen : st.rk a < f.chunk.length := by
    have := congrArg List.length hd; simp at this; omega
  refine ⟨st', ⟨?_, ?_, ?_, I.mem, ?_, ?_, ?_, ?_, ?_, I.pendNil, ?_, ?_⟩, ?_⟩
  · refine { I.shape with nonpart := fun b hb' => ?_, rkLe := fun b => ?_, fresh := fun b hb => ?_ }
    · have hba : b ≠ a := fun e => by rw [e, body_reader f one ha] at hb'; cases hb'
      exact (same b hba).2.trans (I.shape.nonpart b hb')
    · by_cases e : b = a
      · subst e; simp [st']; omega
      · simpa [st', Function.update_of_ne e] using I.shape.rkLe b
    · by_cases e : b = a
      · subst e; rw [hrw] at hb; cases hb
      · simpa [st', Function.update_of_ne e] using I.shape.fresh b hb
  · refine cur_update I.cur same ?_
    show CurAt (enc a) a (f.codeOf st' a) (Function.update st.ph a .ready a) _
    rw [Function.update_self, codeOf_reader one st' ha]; rfl
  · intro b entry hb'
    by_cases e : b = a
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_reader one st ha, hcode] at this
      rw [codeOf_reader one st' ha, hcode']; exact .copy v this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) id (fun _ h => h) (fun _ => le_refl _) id
    · rw [List.mem_singleton] at hy; subst hy
      exact Or.inr ⟨ha, hrw, Or.inr (Or.inl ⟨(p, v), hpv, rfl⟩)⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax w _ => ?_)
    obtain ⟨rfl, rfl, -⟩ := hacc q k' m' ax
    have w' : k.writes = true := by simpa [AccessKind.writes] using w
    obtain ⟨iw, x0, hx0, px0, wb⟩ := I.waitFact a hrw
    have hiw := (List.getElem?_eq_some_iff.mp hx0).1
    exact ((wb i y q k m hy ay w' (List.mem_map_of_mem (f := Prod.fst) hpv)).mono [x]).trans
      (.po hiw (by rw [getElem?_snoc_lt hiw]; exact hx0) List.getElem?_concat_length px0 rfl)
  · intro hf
    obtain ⟨iF, fa⟩ := I.flagFact hf
    exact ⟨iF, fa.snoc (fun k m ax w => nw _ k m ax w) (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro b hb
    obtain ⟨iw, wa⟩ := I.waitFact b hb
    exact ⟨iw, wa.snoc (fun q k m ax w => (nw q k m ax w).elim)⟩
  · intro h
    obtain ⟨iI, ia, pe⟩ := I.initFact h
    exact ⟨iI, ia.snoc (fun q k m ax w => (nw q k m ax w).elim), pe⟩
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [x, loadEm] using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [x, loadEm] using this
  · apply measure_lt one X.valid.uniqueReaders (Or.inr ha)
    · show 2 * weight (f.codeOf st' a) + (if Function.update st.ph a .ready a = .ready then 1 else 0) <
        2 * weight (f.codeOf st a) + (if st.ph a = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_reader one st' ha, codeOf_reader one st ha, hcode, hcode']
      simp [weight, store]; omega
    · intro b hb
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph a .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hb, (same b hb).1]; rfl
    · exact le_refl _

theorem reader_store_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {a : Agent} (ha : a ∈ f.readers) (hw : st.ph a = .waiting)
    (hrw : st.rw a = true) (hmid : st.rmid a = true)
    {p : Addr} {v : MemCell} {rest : List (Addr × MemCell)}
    (hd : f.chunk.drop (st.rk a) = (p, v) :: rest)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P} {final : Machine}
    {values : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting h t k))
    (hcur : c.pc a = (nextAction a (enc a) (f.rCode st a)).cursor)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    ∃ st', Inv f l s enc { final with pc := Function.update c.pc a (some (.ready (k values))) } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have one := X.valid.oneRole
  have hpv : (p, v) ∈ f.chunk := by
    rw [← List.take_append_drop (st.rk a) f.chunk, hd]; simp
  let st' : St := { st with
    rk := Function.update st.rk a (st.rk a + 1),
    rmid := Function.update st.rmid a false, ph := Function.update st.ph a .ready }
  have hcode : f.rCode st a = .emit (.access .store (f.receipt a p) .plain) (.store v) :: f.rCode st' a := by
    simp [rCode, st', hrw, hmid, hd, midCode, drop_succ_of_drop hd, store]
  rw [hcode] at hcur
  obtain ⟨mem, pend, val, fire, eq⟩ := fire_emit atPC hcur events
  rw [eq]
  cases fire
  have same : ∀ b, b ≠ a → f.codeOf st' b = f.codeOf st b ∧ st'.ph b = st.ph b :=
    fun b hb => ⟨codeOf_reader_update st st' hb rfl rfl rfl (Function.update_of_ne hb _ _)
      (Function.update_of_ne hb _ _), Function.update_of_ne hb _ _⟩
  let q0 := f.receipt a p
  let x : Occurrence := .issued a ⟨a, .access .store q0 .plain, .store v⟩
  have hacc : ∀ q k m, x.access q k m → q = q0 ∧ k = .store ∧ m = .plain := by
    intro q k m ax
    simp only [x, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    exact ⟨ax.2.1, ax.1, ax.2.2⟩
  have nf : ∀ q k m, x.access q k m → q ≠ f.flag ∧ q ∉ f.chunk.map Prod.fst ∧ q ∉ f.staged.map Prod.fst := by
    intro q k m ax
    obtain ⟨rfl, -, -⟩ := hacc q k m ax
    exact ⟨sep.r_flag a ha (p, v) hpv, sep.r_ck a ha (p, v) hpv, sep.r_sk a ha (p, v) hpv⟩
  have htake : (f.receipts a).take (st.rk a + 1) = (f.receipts a).take (st.rk a) ++ [(q0, v)] := by
    rw [receipts_eq, ← List.map_take, ← List.map_take, take_succ_of_drop hd]; simp [q0]
  have hlen : st.rk a < f.chunk.length := by
    have := congrArg List.length hd; simp at this; omega
  refine ⟨st', ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, I.pendNil, ?_, ?_⟩, ?_⟩
  · refine { I.shape with nonpart := fun b hb' => ?_, rkLe := fun b => ?_, fresh := fun b hb => ?_ }
    · have hba : b ≠ a := fun e => by rw [e, body_reader f one ha] at hb'; cases hb'
      exact (same b hba).2.trans (I.shape.nonpart b hb')
    · by_cases e : b = a
      · subst e; have := I.shape.rkLe b; simp [st', hmid] at this ⊢; omega
      · simpa [st', Function.update_of_ne e] using I.shape.rkLe b
    · by_cases e : b = a
      · subst e; rw [hrw] at hb; cases hb
      · simpa [st', Function.update_of_ne e] using I.shape.fresh b hb
  · refine cur_update I.cur same ?_
    show CurAt (enc a) a (f.codeOf st' a) (Function.update st.ph a .ready a) _
    rw [Function.update_self, codeOf_reader one st' ha]; rfl
  · intro b entry hb'
    by_cases e : b = a
    · subst e
      have := I.suf _ entry hb'
      rw [codeOf_reader one st ha, hcode] at this
      rw [codeOf_reader one st' ha]; exact .emit this
    · rw [(same b e).1]; exact I.suf b entry hb'
  · obtain ⟨log, hm, hperm⟩ := I.mem
    refine ⟨log ++ [(q0, v)], ?_, ?_⟩
    · show l.cells.put c.mem q0 v = _
      rw [List.foldl_append, ← hm]; rfl
    · refine (hperm.append_right _).trans ?_
      have hD := flatMap_update_perm X.valid.uniqueReaders ha
        (g := fun b => (f.receipts b).take (st.rk b)) (g' := fun b => (f.receipts b).take (st'.rk b))
        (x := (q0, v)) (by simp only [st', Function.update_self]; exact htake)
        (fun b hb => by simp only [st', Function.update_of_ne hb])
      have := (hD.append_left (f.wStores.take st.wk ++
        (if st.wlast && !f.isPut then [(f.flag, OneShotFlag.one)] else []) ++
        (if st.delivered then f.chunk ++ [(f.flag, OneShotFlag.one)] else []))).symm
      simpa [expected, st', List.append_assoc] using this
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) id (fun _ h => h)
        (fun b => by
          show st.rk b ≤ Function.update st.rk a (st.rk a + 1) b
          by_cases e : b = a
          · subst e; simp
          · simp [Function.update_of_ne e]) id
    · rw [List.mem_singleton] at hy; subst hy
      refine Or.inr ⟨ha, hrw, Or.inr (Or.inr ⟨(p, v), ?_, rfl⟩)⟩
      show (p, v) ∈ f.chunk.take (Function.update st.rk a (st.rk a + 1) a)
      rw [Function.update_self, take_succ_of_drop hd]; simp
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax _ _ => ?_)
    obtain ⟨rfl, -, -⟩ := hacc q k' m' ax
    have := receipt_access I.shape sep ha hpv (I.allowed y (List.mem_of_getElem? hy)) ay
    exact absurd rfl (not_mem_take_of_drop sep.ck hd this)
  · intro hf
    obtain ⟨iF, fa⟩ := I.flagFact hf
    exact ⟨iF, fa.snoc (fun k m ax _ => (nf _ k m ax).1 rfl) (fun q k m ax _ => (nf q k m ax).2.1)⟩
  · intro b hb
    obtain ⟨iw, wa⟩ := I.waitFact b hb
    exact ⟨iw, wa.snoc (fun q k m ax _ => (nf q k m ax).2.1)⟩
  · intro h
    obtain ⟨iI, ia, pe⟩ := I.initFact h
    exact ⟨iI, ia.snoc (fun q k m ax _ => (nf q k m ax).2.2), pe⟩
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa using this
  · apply measure_lt one X.valid.uniqueReaders (Or.inr ha)
    · show 2 * weight (f.codeOf st' a) + (if Function.update st.ph a .ready a = .ready then 1 else 0) <
        2 * weight (f.codeOf st a) + (if st.ph a = .ready then 1 else 0)
      rw [Function.update_self, hw, codeOf_reader one st' ha, codeOf_reader one st ha, hcode]
      simp [weight] <;> omega
    · intro b hb
      show 2 * weight (f.codeOf st' b) + (if Function.update st.ph a .ready b = .ready then 1 else 0) = _
      rw [Function.update_of_ne hb, (same b hb).1]; rfl
    · exact le_refl _

theorem deliver_case {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : c.pending = pre ++ o :: post) (bound : o.transfer.completion = some b) :
    ∃ st', Inv f l s enc { c with
        mem := deliverMemory l.cells c.toMachine o b old
        pending := pre ++ post
        history := c.history ++ [.delivered o.owner o.transfer o.start] } st' ∧
      f.measure st' < f.measure st := by
  have sep := X.sep
  have hact : (f.initiated st && !st.delivered) = true := by
    cases h : (f.initiated st && !st.delivered)
    · rw [I.pendNil h] at outstanding; simp at outstanding
    · rfl
  obtain ⟨hini, hdl⟩ : f.initiated st = true ∧ st.delivered = false := by
    simpa using hact
  have hp : f.isPut = true := by simp [initiated] at hini; exact hini.1
  have hlast : st.wlast = true := by simp [initiated] at hini; exact hini.2
  obtain ⟨iI, ia, pe⟩ := I.initFact hini
  rw [pe hdl] at outstanding
  obtain ⟨rfl, rfl, rfl⟩ : pre = [] ∧ o = ⟨f.writer, f.transfer, iI, f.values⟩ ∧ post = [] := by
    cases pre with
    | nil => simp at outstanding; exact ⟨rfl, outstanding.1.symm, outstanding.2⟩
    | cons _ _ => simp at outstanding
  obtain ⟨tsrc, tdst, tcomp⟩ := transfer_put hp
  rw [tcomp] at bound; cases bound
  obtain ⟨ssnd, slen⟩ := staged_put hp
  have hwk : st.wk = f.wStores.length := I.shape.wlastFull hlast
  -- the delivered data are the chunk values
  have hdata : (f.values.getD (f.transfer.src.map c.mem.cell)) = f.chunk.map Prod.snd := by
    have : f.transfer.src.map c.mem.cell = f.staged.map Prod.snd := by
      rw [tsrc, List.map_map]
      exact List.map_congr_left (fun pv hpv => I.staged_cell X.valid hp hwk hpv)
    unfold values; split <;> simp [this, ssnd]
  have hmem : deliverMemory l.cells c.toMachine ⟨f.writer, f.transfer, iI, f.values⟩
      ⟨.word f.flag, .set, 1, f.release⟩ old =
      l.cells.put (f.chunk.foldl (fun m e => l.cells.put m e.1 e.2) c.mem) f.flag one := by
    simp only [deliverMemory, bumpMem]
    rw [hdata, tdst]
    have : (f.chunk.map Prod.fst).zip (f.chunk.map Prod.snd) = f.chunk := by
      have := List.zip_unzip f.chunk; rwa [List.unzip_eq_map] at this
    rw [this]; simp [SignalOp.apply, one]
  rw [hmem]
  let st' : St := { st with delivered := true }
  let x : Occurrence := .delivered f.writer f.transfer iI
  have hacc : ∀ q k m, x.access q k m →
      (k = .store ∧ q ∈ f.chunk.map Prod.fst ∧ m = .plain) ∨
      (f.transfer.nbi = true ∧ k = .load ∧ q ∈ f.staged.map Prod.fst ∧ m = .plain) ∨
      (k = .store ∧ q = f.flag ∧ m = f.release) := fun q k m ax => complete_access hp ax
  have hfw : f.flagWritten st = false := by simp [flagWritten, hp, hdl]
  obtain ⟨xI, hxI, pxI, exI, wbI⟩ := ia
  have hiI := (List.getElem?_eq_some_iff.mp hxI).1
  -- nothing has touched the chunk yet
  have chunkFresh : ∀ y ∈ c.history, ∀ q k m, y.access q k m → q ∈ f.chunk.map Prod.fst → False := by
    intro y hy q k m ay hq
    rcases chunk_access I.shape sep (I.allowed y hy) ay hq with ⟨h, -⟩ | ⟨h, -⟩ | ⟨a, h, -⟩
    · rw [hp] at h; cases h
    · rw [hdl] at h; cases h
    · rw [I.shape.not_rw hfw a] at h; cases h
  refine ⟨st', ⟨?_, I.cur, I.suf, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · exact { I.shape with
      rdr := fun a h => ⟨(I.shape.rdr a h).1, by simp [flagWritten, st']⟩,
      delivInit := fun _ => hini }
  · obtain ⟨log, hm, hperm⟩ := I.mem
    refine ⟨log ++ (f.chunk ++ [(f.flag, one)]), ?_, ?_⟩
    · show _ = _; rw [List.foldl_append, List.foldl_append, ← hm]; rfl
    · refine (hperm.append_right _).trans ?_
      have := (perm_mid (f.wStores.take st.wk ++ (if st.wlast && !f.isPut then [(f.flag, one)] else []))
        (f.chunk ++ [(f.flag, one)]) (f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)))).symm
      simpa [expected, st', hdl, List.append_assoc] using this
  · intro y hy
    rcases List.mem_append.mp hy with hy | hy
    · exact (I.allowed y hy).mono (le_refl _) id (fun _ h => h) (fun _ => le_refl _) (fun _ => rfl)
    · rw [List.mem_singleton] at hy; subst hy; exact ⟨rfl, rfl, rfl⟩
  · refine I.noRace.snoc (fun i y q k k' m m' hy ay ax w _ => ?_)
    have ymem := List.mem_of_getElem? hy
    rcases hacc q k' m' ax with ⟨-, hq, -⟩ | ⟨-, rfl, hq, -⟩ | ⟨-, rfl, -⟩
    · exact (chunkFresh y ymem q k m ay hq).elim
    · have w' : k.writes = true := by simpa [AccessKind.writes] using w
      exact ((wbI i y q k m hy ay w' hq).mono [x]).trans
        (.init hiI (by rw [getElem?_snoc_lt hiI]; exact hxI) exI List.getElem?_concat_length)
    · exact (flag_untouched I.shape sep hfw (I.allowed y ymem) ay).elim
  · intro _
    refine ⟨c.history.length, x, _, List.getElem?_concat_length, rfl, ?_, ?_, ?_⟩
    · simp [Event.releaseOf?, tcomp]
    · intro i y k m hy ay _
      rcases snoc_cases hy with ⟨_, hy⟩ | ⟨e, -⟩
      · exact (flag_untouched I.shape sep hfw (I.allowed y (List.mem_of_getElem? hy)) ay).elim
      · exact e
    · intro i y q k m hy ay _ hq
      rcases snoc_cases hy with ⟨_, hy⟩ | ⟨e, -⟩
      · exact (chunkFresh y (List.mem_of_getElem? hy) q k m ay hq).elim
      · exact Or.inl e
  · intro a h; rw [I.shape.not_rw hfw a] at h; cases h
  · intro _
    refine ⟨iI, ⟨xI, by rw [getElem?_snoc_lt hiI]; exact hxI, pxI, exI, wbI.snoc ?_⟩,
      fun h => by simp [st'] at h⟩
    intro q k m ax w hq
    rcases hacc q k m ax with ⟨-, hc, -⟩ | ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩
    · exact sep.sk_ck q hq hc
    · simp [AccessKind.writes] at w
    · exact sep.flag_sk hq
  · intro _; rfl
  · intro t; have := I.inits t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    simpa [st'] using this
  · intro t; have := I.comps t
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
      Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil] at this ⊢
    by_cases e : t = f.transfer
    · subst e; simp [st', hdl] at this ⊢; exact this
    · simp [st', e, Ne.symm e] at this ⊢; exact this
  · have hc : ∀ b, f.cost st' b = f.cost st b := fun _ => rfl
    have hb : f.bit st' = 0 := by simp [bit, st']
    have hb' : f.bit st = 1 := by simp [bit, hp, hdl]
    unfold measure
    rw [hc, List.map_congr_left (fun b _ => hc b), hb, hb']; omega

/-! ### Every step preserves the invariant and lowers the measure -/

theorem waiting_of {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st) {a : Agent}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → P}
    (atPC : c.pc a = some (.waiting h t k)) :
    st.ph a = .waiting ∧ f.codeOf st a ≠ [] ∧
      c.pc a = (nextAction a (enc a) (f.codeOf st a)).cursor := by
  have hc := I.cur a
  cases hph : st.ph a with
  | ready => rw [hph] at hc; simp only [CurAt] at hc; rw [hc] at atPC; cases atPC
  | done => rw [hph] at hc; simp only [CurAt] at hc; rw [hc.1] at atPC; cases atPC
  | waiting => rw [hph] at hc; exact ⟨rfl, hc⟩

theorem inv_step {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c c' : Config P} {st : St} {ch : Choice}
    (I : Inv f l s enc c st) (move : step l c ch c') :
    ∃ st', Inv f l s enc c' st' ∧ f.measure st' < f.measure st := by
  have one := X.valid.oneRole
  cases move with
  | segment atPC code _ _ success => exact seg_case X I atPC code success
  | deliver outstanding bound _ _ _ _ _ => exact deliver_case X I outstanding bound
  | @fire a h t k final values atPC _ events =>
    obtain ⟨hw, hne, hcur⟩ := waiting_of I atPC
    by_cases ew : a = f.writer
    · subst ew
      rw [codeOf_writer] at hne hcur
      cases hl : st.wlast
      · cases hd : f.wStores.drop st.wk with
        | cons pv rest => obtain ⟨p, v⟩ := pv; exact writer_store_case X I hw hl hd atPC hcur events
        | nil =>
          have hwk : st.wk = f.wStores.length :=
            le_antisymm I.shape.wkLe (List.drop_eq_nil_iff.mp hd)
          cases hp : f.isPut
          · exact writer_signal_case X I hw hl hp hwk atPC hcur events
          · exact writer_initiate_case X I hw hl hp hwk atPC hcur events
      · simp [wCode, hl] at hne
    · by_cases er : a ∈ f.readers
      · rw [codeOf_reader one st er] at hne hcur
        cases hrw : st.rw a
        · exact reader_wait_case X I er hw hrw atPC hcur events
        · cases hd : f.chunk.drop (st.rk a) with
          | nil =>
            exfalso; apply hne
            cases hm : st.rmid a <;> simp [rCode, hrw, hm, hd, midCode, copies]
          | cons pv rest =>
            obtain ⟨p, v⟩ := pv
            cases hm : st.rmid a
            · exact reader_load_case X I er hw hrw hm hd atPC hcur events
            · exact reader_store_case X I er hw hrw hm hd atPC hcur events
      · exact absurd (by simp [codeOf, ew, er]) hne

/-! ### The initial state and every reachable state -/

def st0 (f : OneShotFlag) : St where
  wk := 0
  wlast := false
  rw := fun _ => false
  rk := fun _ => 0
  rmid := fun _ => false
  delivered := false
  ph := fun a => if (f.body a).isSome then .ready else .done

theorem not_part {f : OneShotFlag} {a : Agent} (h : f.body a = none) :
    a ≠ f.writer ∧ a ∉ f.readers := by
  refine ⟨fun e => ?_, fun ha => ?_⟩
  · subst e; simp [body] at h
  · by_cases e : a = f.writer
    · subst e; simp [body] at h
    · simp [body, e, ha] at h

theorem codeOf_none {f : OneShotFlag} (st : St) {a : Agent} (h : f.body a = none) :
    f.codeOf st a = [] := by
  simp [codeOf, (not_part h).1, (not_part h).2]

theorem codeOf_st0 {f : OneShotFlag} (one : f.writer ∉ f.readers) {a : Agent} {entry : List Instr}
    (h : f.body a = some entry) : f.codeOf f.st0 a = entry := by
  rcases part_of h with rfl | ha
  · rw [body_writer] at h; cases h
    simp [codeOf, wCode, st0, writerCode]
  · rw [body_reader f one ha] at h; cases h
    rw [codeOf_reader one _ ha]; simp [rCode, st0]

theorem inv_init {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) : Inv f l s enc (l.initial s) f.st0 := by
  have one := X.valid.oneRole
  refine ⟨⟨fun a h => by simp [st0, h], Nat.zero_le _, fun h => by simp [st0] at h,
      fun a h => by simp [st0] at h, fun a => by simp [st0], fun _ _ => ⟨rfl, rfl⟩,
      fun h => by simp [st0] at h⟩, ?_, ?_, ⟨[], rfl, ?_⟩, ?_, ?_, ?_, ?_, ?_, fun _ => rfl, ?_, ?_⟩
  · intro a
    show CurAt (enc a) a (f.codeOf f.st0 a) (f.st0.ph a) ((l.start a).map Cursor.ready)
    rw [X.start a]
    cases hb : f.body a with
    | none => simp [st0, hb, CurAt, codeOf_none _ hb]
    | some e => rw [codeOf_st0 one hb]; simp [st0, hb, CurAt]
  · intro a e hb; rw [codeOf_st0 one hb]; exact .start
  · simp [expected, st0]
  · intro x hx; simp [Launch.initial] at hx
  · intro i j x y p k k' m m' _ hx; simp [Launch.initial] at hx
  · intro h; simp [flagWritten, st0] at h
  · intro a h; simp [st0] at h
  · intro h; simp [initiated, st0] at h
  · intro t; simp [Launch.initial, Machine.trace, initiated, st0]
  · intro t; simp [Launch.initial, Machine.trace, st0]

theorem inv_run {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c c' : Config P} {sched : Schedule}
    (run : Run l c sched c') : ∀ {st}, Inv f l s enc c st → ∃ st', Inv f l s enc c' st' := by
  induction run with
  | nil => exact fun I => ⟨_, I⟩
  | cons move _ ih =>
    intro st I
    obtain ⟨st', I', -⟩ := inv_step X I move
    exact ih I'

/-! ### No fault -/

theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem inflight_of {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st)
    {p : Addr} (h : InFlight c.trace p) :
    f.isPut = true ∧ f.initiated st = true ∧ st.delivered = false ∧ p ∈ f.chunk.map Prod.fst := by
  obtain ⟨t, pos, hp⟩ := h
  unfold Transfer.pending at pos
  rw [I.inits t, I.comps t] at pos
  by_cases e : t = f.transfer
  · subst e
    cases hi : f.initiated st <;> cases hd : st.delivered <;> simp [hi, hd] at pos
    have hput : f.isPut = true := by simp [initiated] at hi; exact hi.1
    exact ⟨hput, rfl, rfl, by rw [← (transfer_put hput).2.1]; exact hp⟩
  · simp [e] at pos

theorem pf_not_bump {s : Machine} {x : Emission} (h : ∀ b, x.event ≠ .bump b) :
    ¬ PendingFence s x := by
  rintro (⟨-, -, -, -, b, -, -, -, -, -, -, e, -⟩ | ⟨⟨n, o, e⟩, -⟩)
  · exact h b e
  · exact h _ e

theorem pf_nil {s : Machine} {x : Emission} (h : s.pending = []) : ¬ PendingFence s x := by
  rintro (⟨old, hold, -⟩ | ⟨-, old, hold, -⟩) <;> simp [h] at hold

theorem fire_one {P : Type} {l : Launch P} {c : Config P} {a : Agent} {x : Emission}
    {k : List (Option MemCell) → P} (atPC : c.pc a = some (.waiting x [] k)) (hx : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor)
    (avail : ∀ kk p m, (kk, p, m) ∈ x.event.accesses → ¬ InFlight c.trace p)
    (ord : ¬ PendingFence c.toMachine x) {mem : DistState} {pend : List Outstanding}
    {v : Option MemCell} (fire : Fire l c.toMachine x mem pend v) :
    ∃ next, step l c (.agent a) next :=
  ⟨_, .fire atPC (fun y hy => by
      rw [List.mem_singleton] at hy; subst hy; rw [hx]; exact within_self a)
    (.cons acc avail ord fire (.nil _))⟩

theorem emit_cursor {P : Type} {c : Config P} {a : Agent} {e : List Instr → P} {ev : Event}
    {d : AccessValue} {r : List Instr} (hc : c.pc a = (nextAction a e (.emit ev d :: r)).cursor) :
    c.pc a = some (.waiting ⟨a, ev, d⟩ [] (fun _ => e r)) := by
  rw [hc]; rfl

theorem copy_cursor {P : Type} {c : Config P} {a : Agent} {e : List Instr → P} {src dst : Addr}
    {r : List Instr} (hc : c.pc a = (nextAction a e (.copy src dst :: r)).cursor) :
    ∃ k, c.pc a = some (.waiting ⟨a, .access .load src .plain, .noValue⟩ [] k) :=
  ⟨_, by rw [hc]; rfl⟩

theorem running_of_code {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st) {a : Agent}
    (hne : f.codeOf st a ≠ []) : c.pc a ≠ none := by
  have hc := I.cur a
  cases hph : st.ph a <;> rw [hph] at hc <;> simp only [CurAt] at hc
  · rw [hc]; simp
  · rw [hc.2]
    obtain ⟨i, r, e⟩ := List.exists_cons_of_ne_nil hne
    rw [e]; cases i <;> simp [nextAction, Next.cursor]
  · exact absurd hc.2 hne

theorem code_nil_of_none {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} {c : Config P} {st : St} (I : Inv f l s enc c st) {a : Agent}
    (h : c.pc a = none) : f.codeOf st a = [] := by
  by_contra hne; exact running_of_code I hne h

theorem readerCode_ne_nil (f : OneShotFlag) (a : Agent) : f.readerCode a ≠ [] := by
  simp [readerCode]

theorem complete_accessible {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    (valid : f.Valid l s) (hp : f.isPut = true) :
    (Event.complete f.transfer).AccessibleBy l.symm f.writer := by
  intro kk q mm hq
  apply valid.writerAccess
  rcases complete_access hp hq with ⟨-, h, -⟩ | ⟨-, -, h, -⟩ | ⟨-, rfl, -⟩
  · simp only [List.mem_cons, List.map_append, List.mem_append]; exact Or.inr (Or.inr h)
  · simp only [List.mem_cons, List.map_append, List.mem_append]; exact Or.inr (Or.inl h)
  · exact List.mem_cons_self

theorem w_access {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    (valid : f.Valid l s) {p : Addr} (h : p ∈ f.wStores.map Prod.fst) :
    AccessibleAt l.symm f.writer p := by
  apply valid.writerAccess
  simp only [List.mem_cons, List.map_append, List.mem_append]
  rcases f.wStores_keys p h with ⟨-, h⟩ | ⟨-, h⟩
  · exact Or.inr (Or.inr h)
  · exact Or.inr (Or.inl h)

theorem r_access {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    (valid : f.Valid l s) {a : Agent} (ha : a ∈ f.readers) {p : Addr}
    (h : p = f.flag ∨ p ∈ f.chunk.map Prod.fst ∨ ∃ pv ∈ f.chunk, p = f.receipt a pv.1) :
    AccessibleAt l.symm a p := by
  apply valid.readerAccess a ha
  simp only [List.mem_cons, List.map_append, List.mem_append]
  rcases h with h | h | ⟨pv, hpv, rfl⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · refine Or.inr (Or.inr ?_)
    rw [receipts_eq, List.map_map]
    exact List.mem_map_of_mem hpv

/-- An agent with a cursor can move, unless it is a reader waiting for an unwritten flag. -/
theorem agent_ok {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) {a : Agent} {cur : Cursor P} (atPC : c.pc a = some cur) :
    (∃ next, step l c (.agent a) next) ∨
      (f.flagWritten st = false ∧ a ∈ f.readers ∧ ∃ h t k, cur = .waiting h t k ∧
        (∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a c.toMachine (h :: t)) := by
  have one := X.valid.oneRole
  have sep := X.sep
  have V := X.valid
  cases cur with
  | ready pc =>
    left
    have hc := I.cur a
    obtain ⟨entry, hb⟩ : ∃ entry, f.body a = some entry := by
      cases hb : f.body a with
      | none =>
        have := I.shape.nonpart a hb
        rw [this] at hc; simp only [CurAt] at hc; rw [hc.1] at atPC; cases atPC
      | some e => exact ⟨e, rfl⟩
    have hready : st.ph a = .ready := by
      cases hph : st.ph a with
      | ready => rfl
      | waiting =>
        rw [hph] at hc; simp only [CurAt] at hc
        exact absurd (atPC.symm.trans hc.2).symm (cursor_not_ready _ _ _ _)
      | done => rw [hph] at hc; simp only [CurAt] at hc; rw [hc.1] at atPC; cases atPC
    rw [hready] at hc; simp only [CurAt] at hc
    have hpc : pc = enc a (f.codeOf st a) := by
      have := atPC.symm.trans hc; simp only [Option.some.injEq, Cursor.ready.injEq] at this; exact this
    have segEq := (X.prog a entry hb _ (I.suf a entry hb)).1
    refine ⟨_, step.segment (mem := c.mem) atPC rfl ?_ ?_ ?_⟩
    · rw [hpc, segEq]; rfl
    · intro p hp; rw [hpc, segEq] at hp; simp [idleSegment] at hp
    · rw [hpc, segEq]; rfl
  | waiting h t k =>
    obtain ⟨hw, hne, hcur⟩ := waiting_of I atPC
    have noFl : ∀ {p}, f.initiated st = false → ¬ InFlight c.trace p := fun hi fl => by
      rw [(inflight_of I fl).2.1] at hi; cases hi
    have noCk : ∀ {p}, p ∉ f.chunk.map Prod.fst → ¬ InFlight c.trace p := fun hp fl =>
      hp (inflight_of I fl).2.2.2
    by_cases ew : a = f.writer
    · subst ew
      left
      rw [codeOf_writer] at hne hcur
      cases hl : st.wlast
      · have hini : f.initiated st = false := by simp [initiated, hl]
        cases hd : f.wStores.drop st.wk with
        | cons pv rest =>
          obtain ⟨p, v⟩ := pv
          have hmem : (p, v) ∈ f.wStores := by
            rw [← List.take_append_drop st.wk f.wStores, hd]; simp
          have hcode : f.wCode st = .emit (.access .store p .plain) (.store v) :: f.wCode
              { st with wk := st.wk + 1 } := by
            simp [wCode, hl, hd, drop_succ_of_drop hd, store]
          rw [hcode] at hcur
          refine fire_one (emit_cursor hcur) rfl ?_ ?_ (pf_not_bump (fun _ h => by cases h))
            (Fire.store _ p .plain v)
          · intro kk q mm hq
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
            obtain ⟨-, rfl, -⟩ := hq
            exact w_access V (List.mem_map_of_mem (f := Prod.fst) hmem)
          · intro _ _ _ _; exact noFl hini
        | nil =>
          have hwk : st.wk = f.wStores.length :=
            le_antisymm I.shape.wkLe (List.drop_eq_nil_iff.mp hd)
          cases hp : f.isPut
          · have hcode : f.wCode st = [.emit (.bump ⟨.word f.flag, .set, 1, f.release⟩) .noValue] := by
              simp [wCode, hl, hwk, lastEvent_direct hp]
            rw [hcode] at hcur
            have hpend : c.pending = [] := I.pendNil (by simp [hini])
            refine fire_one (emit_cursor hcur) rfl ?_ ?_ (pf_nil hpend)
              (Fire.bump _ ⟨.word f.flag, .set, 1, f.release⟩ 0 (fun h => by cases h))
            · intro kk q mm hq
              simp [Event.accesses, Bump.accesses] at hq
              rw [hq.2.1]; exact V.writerAccess _ List.mem_cons_self
            · intro _ _ _ _; exact noFl hini
          · have hcode : f.wCode st = [.emit (.initiate f.transfer) .noValue] := by
              simp [wCode, hl, hwk, lastEvent_put hp]
            rw [hcode] at hcur
            obtain ⟨tsrc, tdst, -⟩ := transfer_put hp
            obtain ⟨-, slen⟩ := staged_put hp
            refine fire_one (emit_cursor hcur) rfl ?_ ?_ (pf_not_bump (fun _ h => by cases h))
              (Fire.initiate _ f.transfer (by rw [tsrc, tdst]; simp [slen]))
            · intro kk q mm hq
              rcases lastEvent_access (f := f) (by rw [lastEvent_put hp]; exact hq) with
                ⟨h, -⟩ | ⟨-, -, h, -⟩
              · rw [hp] at h; cases h
              · exact w_access V (by rw [wStores_put hp]; exact h)
            · intro _ _ _ _; exact noFl hini
      · simp [wCode, hl] at hne
    · by_cases er : a ∈ f.readers
      · rw [codeOf_reader one st er] at hne hcur
        cases hrw : st.rw a
        · obtain ⟨hrk0, hmid0⟩ := I.shape.fresh a hrw
          have hcode : f.rCode st a = .emit (.wait (.word f.flag) .eq 1 f.acquire) .noValue ::
              f.copies a f.chunk := by
            simp [rCode, hrw, readerCode, wait]
          rw [hcode] at hcur
          have acc : (Event.wait (.word f.flag) .eq 1 f.acquire).AccessibleBy l.symm a := by
            intro kk q mm hq
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
            rw [hq.2.1]; exact r_access V er (Or.inl rfl)
          have avail : ∀ kk q mm, (kk, q, mm) ∈ (Event.wait (.word f.flag) .eq 1 f.acquire).accesses →
              ¬ InFlight c.trace q := by
            intro kk q mm hq
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
            rw [hq.2.1]; exact noCk sep.flag_ck
          have fc := I.flag_cell V sep
          cases hf : f.flagWritten st
          · right
            refine ⟨rfl, er, h, t, k, rfl, ?_, ?_⟩
            · have e := atPC.symm.trans (emit_cursor hcur)
              simp only [Option.some.injEq, Cursor.waiting.injEq] at e
              obtain ⟨rfl, rfl, -⟩ := e
              intro y hy; rw [List.mem_singleton] at hy; subst hy; exact within_self a
            · have e := atPC.symm.trans (emit_cursor hcur)
              simp only [Option.some.injEq, Cursor.waiting.injEq] at e
              obtain ⟨rfl, rfl, -⟩ := e
              refine ⟨[], _, [], c.toMachine, [], rfl, .nil _, acc, avail,
                Or.inr ⟨.word f.flag, .eq, 1, f.acquire, 0, rfl, rfl, ?_, by simp [Cmp.holds]⟩⟩
              rw [hf] at fc
              show (c.mem.cell f.flag).readAs .nat = some 0
              rw [fc]; simp
          · left
            rw [hf] at fc
            refine fire_one (emit_cursor hcur) rfl acc avail (pf_not_bump (fun _ h => by cases h))
              (Fire.wait _ (.word f.flag) .eq 1 f.acquire 1 ?_ rfl)
            show (c.mem.cell f.flag).readAs .nat = some 1
            rw [fc]; simp [OneShotFlag.one]
        · left
          have hfw := (I.shape.rdr a hrw).2
          cases hd : f.chunk.drop (st.rk a) with
          | nil =>
            exfalso; apply hne
            cases hm : st.rmid a <;> simp [rCode, hrw, hm, hd, midCode, copies]
          | cons pv rest =>
            obtain ⟨p, v⟩ := pv
            have hpv : (p, v) ∈ f.chunk := by
              rw [← List.take_append_drop (st.rk a) f.chunk, hd]; simp
            cases hm : st.rmid a
            · have hcode : f.rCode st a = .copy p (f.receipt a p) :: f.copies a rest := by
                simp [rCode, hrw, hm, hd, copies]
              rw [hcode] at hcur
              obtain ⟨k', hk'⟩ := copy_cursor hcur
              refine fire_one hk' rfl ?_ ?_ (pf_not_bump (fun _ h => by cases h)) (Fire.load _ p .plain)
              · intro kk q mm hq
                simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
                rw [hq.2.1]; exact r_access V er (Or.inr (Or.inl (List.mem_map_of_mem hpv)))
              · intro kk q mm _ fl
                obtain ⟨hput, -, hdl, -⟩ := inflight_of I fl
                simp [flagWritten, hput, hdl] at hfw
            · have hcode : f.rCode st a =
                  .emit (.access .store (f.receipt a p) .plain) (.store v) :: f.copies a rest := by
                simp [rCode, hrw, hm, hd, midCode, store]
              rw [hcode] at hcur
              refine fire_one (emit_cursor hcur) rfl ?_ ?_ (pf_not_bump (fun _ h => by cases h))
                (Fire.store _ _ .plain v)
              · intro kk q mm hq
                simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
                rw [hq.2.1]; exact r_access V er (Or.inr (Or.inr ⟨(p, v), hpv, rfl⟩))
              · intro kk q mm hq
                simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
                rw [hq.2.1]; exact noCk (sep.r_ck a er (p, v) hpv)
      · exact absurd (by simp [codeOf, ew, er]) hne

theorem no_fault {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) : ¬ Fault l c := by
  have V := X.valid
  have sep := X.sep
  rintro (⟨a, cur, atPC, nostep, hm⟩ | ⟨o, ho, pf⟩)
  · rcases agent_ok X I atPC with hs | ⟨-, -, h, t, k, rfl, owned, blocked⟩
    · exact nostep hs
    · dsimp only at hm; exact hm ⟨owned, blocked⟩
  · have hact : (f.initiated st && !st.delivered) = true := by
      cases e : (f.initiated st && !st.delivered)
      · rw [I.pendNil e] at ho; cases ho
      · rfl
    obtain ⟨hini, hdl⟩ : f.initiated st = true ∧ st.delivered = false := by simpa using hact
    have hput : f.isPut = true := by simp [initiated] at hini; exact hini.1
    obtain ⟨iI, -, pe⟩ := I.initFact hini
    rw [pe hdl, List.mem_singleton] at ho; subst ho
    obtain ⟨-, tdst, tcomp⟩ := transfer_put hput
    have hfw : f.flagWritten st = false := by simp [flagWritten, hput, hdl]
    obtain ⟨a0, ha0⟩ := List.exists_mem_of_ne_nil _ V.hasReaders
    have run0 : c.pc a0 ≠ none := by
      apply running_of_code I
      rw [codeOf_reader V.oneRole st ha0]
      simp [rCode, I.shape.not_rw hfw a0, readerCode_ne_nil]
    rcases pf with acc | ⟨kk, p, mm, hp, dead⟩ | ⟨b, hb, hop, -⟩ | ⟨b, p, hb, hc, hpd⟩
    · exact acc (complete_accessible V hput)
    · apply dead
      rcases complete_access hput hp with ⟨-, h, -⟩ | ⟨nbi, -, h, -⟩ | ⟨-, rfl, -⟩
      · exact Config.live_of_accessible run0 (within_self a0)
          (r_access V ha0 (Or.inr (Or.inl h))).1
      · -- Only an NBI completion loads the staging cells.
        obtain ⟨src, hpub⟩ : ∃ src, f.publish = .put src true := by
          unfold transfer at nbi
          cases e : f.publish with
          | direct => simp [e] at nbi
          | put src b => simp [e] at nbi; subst nbi; exact ⟨src, rfl⟩
        obtain ⟨r, hr⟩ := V.stagedGlobal src hpub p h
        rw [hr]; trivial
      · exact Config.live_of_accessible run0 (within_self a0) (r_access V ha0 (Or.inl rfl)).1
    · rw [tcomp] at hb; cases hb; cases hop
    · rw [tcomp] at hb; cases hb; cases hc
      rw [tdst] at hpd; exact sep.flag_ck hpd

/-! ### Completion -/

theorem progress {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) (nc : ¬ Complete c) : ∃ ch c', step l c ch c' := by
  have V := X.valid
  have sep := X.sep
  by_cases hwpc : c.pc f.writer = none
  · have hl : st.wlast = true := by
      have := code_nil_of_none I hwpc
      rw [codeOf_writer] at this
      cases hl : st.wlast
      · simp [wCode, hl] at this
      · rfl
    by_cases hact : (f.initiated st && !st.delivered) = true
    · obtain ⟨hini, hdl⟩ : f.initiated st = true ∧ st.delivered = false := by simpa using hact
      have hput : f.isPut = true := by simp [initiated] at hini; exact hini.1
      obtain ⟨iI, -, pe⟩ := I.initFact hini
      obtain ⟨-, tdst, tcomp⟩ := transfer_put hput
      refine ⟨_, _, step.deliver (pre := []) (post := []) (o := ⟨f.writer, f.transfer, iI, f.values⟩)
        (old := 0) (by rw [pe hdl]; rfl) tcomp
        (fun h => by cases h) (fun _ h => by cases h) ?_ (complete_accessible V hput)
        (fun _ _ _ _ _ h => by cases h)⟩
      intro p hp; cases hp
      show f.flag ∉ f.transfer.dst
      rw [tdst]; exact sep.flag_ck
    · have hpend : c.pending = [] := I.pendNil (by simpa using hact)
      have hfw : f.flagWritten st = true := by
        cases hp : f.isPut
        · simp [flagWritten, hl, hp]
        · have : st.delivered = true := by
            simpa [initiated, hp, hl] using hact
          simp [flagWritten, this]
      obtain ⟨a, ha⟩ : ∃ a, c.pc a ≠ none := by
        by_contra hn
        simp only [not_exists, ne_eq, not_not] at hn
        exact nc ⟨hn, fun o ho => by rw [hpend] at ho; cases ho⟩
      obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp ha
      rcases agent_ok X I hcur with ⟨next, mv⟩ | ⟨h, -⟩
      · exact ⟨_, _, mv⟩
      · rw [hfw] at h; cases h
  · obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp hwpc
    rcases agent_ok X I hcur with ⟨next, mv⟩ | ⟨-, hr, -⟩
    · exact ⟨_, _, mv⟩
    · exact absurd hr V.oneRole

theorem reach {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) : ∀ n (c : Config P) st,
    Inv f l s enc c st → f.measure st < n →
    ∃ sched c', Run l c sched c' ∧ Complete c' ∧ ∃ st', Inv f l s enc c' st'
  | 0, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, c, st, I, h => by
    by_cases hc : Complete c
    · exact ⟨[], c, .nil c, hc, st, I⟩
    · obtain ⟨ch, c', move⟩ := progress X I hc
      obtain ⟨st', I', lt⟩ := inv_step X I move
      obtain ⟨sched, c'', run, comp, inv⟩ := reach X n c' st' I' (by omega)
      exact ⟨ch :: sched, c'', .cons move run, comp, inv⟩

/-! ### The final memory -/

theorem final_mem {P : Type} {f : OneShotFlag} {l : Launch P} {s : DistState}
    {enc : Agent → List Instr → P} (X : Ctx f l s enc) {c : Config P} {st : St}
    (I : Inv f l s enc c st) (comp : Complete c) :
    c.mem = f.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s := by
  have V := X.valid
  have hl : st.wlast = true := by
    have := code_nil_of_none I (comp.1 f.writer)
    rw [codeOf_writer] at this
    cases hl : st.wlast
    · simp [wCode, hl] at this
    · rfl
  have hwk := I.shape.wlastFull hl
  have hrk : ∀ a ∈ f.readers, st.rk a = f.chunk.length := by
    intro a ha
    have hc := code_nil_of_none I (comp.1 a)
    rw [codeOf_reader V.oneRole st ha] at hc
    cases hrw : st.rw a
    · simp [rCode, hrw, readerCode_ne_nil] at hc
    · have hd : f.chunk.drop (st.rk a) = [] := by
        cases hd : f.chunk.drop (st.rk a) with
        | nil => rfl
        | cons pv rest =>
          cases hm : st.rmid a <;> simp [rCode, hrw, hm, hd, midCode, copies] at hc
      have := I.shape.rkLe a
      have := List.drop_eq_nil_iff.mp hd
      split at * <;> omega
  have hD : f.readers.flatMap (fun a => (f.receipts a).take (st.rk a)) = f.readers.flatMap f.receipts :=
    List.flatMap_congr (fun a ha => by
      rw [hrk a ha, List.take_of_length_le]; simp [receipts_eq])
  have hexp : f.expected st = f.sequentialWrites := by
    cases hp : f.isPut
    · have hdl : st.delivered = false := by
        cases hd : st.delivered
        · rfl
        · rw [I.shape.isPut_of_delivered hd] at hp; cases hp
      simp [expected, sequentialWrites, hwk, hl, hp, hdl, hD, wStores_direct hp, staged_direct hp, one]
    · have hdl : st.delivered = true := by
        cases hd : st.delivered
        · obtain ⟨iI, -, pe⟩ := I.initFact (by simp [initiated, hp, hl])
          have := comp.2 _ (by rw [pe hd]; exact List.mem_singleton_self _)
          rw [(transfer_put hp).2.2] at this; cases this
        · rfl
      simp [expected, sequentialWrites, hwk, hl, hp, hdl, hD, wStores_put hp, one]
  obtain ⟨log, hm, hperm⟩ := I.mem
  rw [hexp] at hperm
  rw [hm]
  exact foldl_perm l.cells hperm ((hperm.map Prod.fst).nodup_iff.mpr V.separate) s

/-- UNSIGNED. S6.3/#62. Each reader observes the published chunk. The single flag
write or completion separates its producer's stores from the reader's copies. -/
theorem oneShotFlag_correct {P : Type} (f : OneShotFlag) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (valid : f.Valid l s) (program : Realizes l f.body) :
    Outcome l s (fun final => final =
      f.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) := by
  obtain ⟨enc, start, prog⟩ := program
  have X : Ctx f l s enc := ⟨valid, sep_of f valid.separate, start, prog⟩
  have reachInv : ∀ sched final, Run l (l.initial s) sched final → ∃ st, Inv f l s enc final st :=
    fun _ _ run => inv_run X run (inv_init X)
  have noRace : ∀ {c : Config P} {st}, Inv f l s enc c st → ¬ DataRace l c.history := by
    rintro c st I ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, w, na, nhb⟩
    exact nhb (I.noRace i j x y p k k' m m' lt hx hy ax ay w na).toHB
  refine ⟨⟨⟨sound, fun sched final run => ?_, fun sched final run => ?_⟩,
    fun sched final run comp => ?_⟩, ?_⟩
  · obtain ⟨st, I⟩ := reachInv sched final run; exact noRace I
  · obtain ⟨st, I⟩ := reachInv sched final run; exact no_fault X I
  · obtain ⟨st, I⟩ := reachInv sched final run; exact final_mem X I comp
  · obtain ⟨sched, c', run, comp, st', I'⟩ := reach X _ _ _ (inv_init X) (Nat.lt_succ_self _)
    exact ⟨sched, c', run, comp, noRace I'⟩

end OneShotFlag
end VeriTile.Dist.Protocol
