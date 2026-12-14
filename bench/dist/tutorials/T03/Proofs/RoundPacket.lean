import bench.dist.tutorials.T03.Proofs.RoundOrder

/-! Unsigned #1433. Physical packet and bank layout for arbitrary world
size and node split. A pair names the original source and final PE, even
when the blocking put is issued by a relay. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton


/-- Definitionally the host's parity names. Keep the communication proof
independent of the concrete source replay in HostRounds. -/
def bankName (signal : Bool) (counter : Nat) : RegionName :=
  if signal then (if counter%2=0 then "flag0" else "flag1")
  else (if counter%2=0 then "buf0" else "buf1")

variable {n l rounds : Nat}

def rank (r : PE n l) : Nat := (finProdFinEquiv r).val

def addr (width : Nat) (q : Fin rounds) (d s : PE n l) (i : Nat) : Addr :=
  ⟨.global (rank d), bankName Bool.false (11 + q.val), rank s * width + i⟩

def word (q : Fin rounds) (p : Pair n l) : Addr :=
  ⟨.global (rank (dst p)), bankName Bool.true (count q), rank (src p)⟩

def signal (q : Fin rounds) (p : Pair n l) : Bump :=
  ⟨.word (word q p), .set, count q, .shmem .release⟩

def pollEv (q : Fin rounds) (p : Pair n l) : Event :=
  .wait (.word (word q p)) .eq (count q) (.shmem .acquire)

/-- Only K4's cross-node same-local-index path uses a nonblocking put. -/
def nbi (k4 : Bool) (p : Pair n l) : Bool :=
  k4 && decide ((src p).2 = (dst p).2)

def payload (width : Nat) (q : Fin rounds) (d s : PE n l) : List Addr :=
  (List.range width).map (addr width q d s)

def packet (k4 : Bool) (width : Nat) (q : Fin rounds) (p : Pair n l) : Transfer :=
  ⟨payload width q (issuer k4 p) (src p),payload width q (dst p) (src p),
    nbi k4 p, some (signal q p)⟩

theorem rank_inj {r u : PE n l} (eq : rank r = rank u) : r = u :=
  finProdFinEquiv.injective (Fin.ext eq)

theorem rank_lt (r : PE n l) : rank r < n*l := (finProdFinEquiv r).isLt

theorem pair_inj {p b : Pair n l} (s : src p = src b) (d : dst p = dst b) : p = b :=
  Subtype.ext (Prod.ext s d)

theorem nbi_direct {k4 : Bool} {p : Pair n l} (h : nbi k4 p = Bool.true) :
    issuer k4 p = src p := by
  simp [nbi] at h
  simp [issuer,h.2]

theorem packet_sizes (k4 : Bool) (width : Nat) (q : Fin rounds) (p : Pair n l) :
    (packet k4 width q p).src.length = (packet k4 width q p).dst.length := by
  simp [packet,payload]

theorem word_ne_addr (q t : Fin rounds) (p : Pair n l) (width i : Nat) (d s : PE n l) :
    word q p ≠ addr width t d s i := by
  intro eq
  have name := congrArg (fun x : Addr => x.region.name) eq
  simp [word,addr,bankName] at name
  split_ifs at name <;> contradiction

theorem word_inj {q t : Fin rounds} {p b : Pair n l} (h : word q p = word t b) :
    flagBank q = flagBank t ∧ p = b := by
  have name := congrArg (fun x : Addr => x.region.name) h
  refine ⟨?_,pair_inj (rank_inj (congrArg Addr.offset h))
    (rank_inj (Space.global.inj (congrArg Addr.space h)))⟩
  simp [word,bankName,count] at name
  unfold flagBank
  split_ifs at name <;> first | contradiction | omega

theorem packet_inj {k4 : Bool} {width : Nat} {q t : Fin rounds} {p b : Pair n l}
    (eq : packet k4 width q p = packet k4 width t b) : q = t ∧ p = b := by
  have done := Option.some.inj (congrArg Transfer.completion eq)
  have same : count q = count t := congrArg Bump.amount done
  have flag : word q p = word t b := Counter.word.inj (congrArg Bump.counter done)
  exact ⟨Fin.ext (Nat.add_left_cancel same),(word_inj flag).2⟩

theorem addr_inj {q t : Fin rounds} {width : Nat} {r d s z : PE n l} {i j : Fin width}
    (eq : addr width q r s i = addr width t d z j) :
    flagBank q = flagBank t ∧ r = d ∧ s = z ∧ i = j := by
  have name := congrArg (fun x : Addr => x.region.name) eq
  have off : rank s * width + i = rank z * width + j := congrArg Addr.offset eq
  have same : rank s = rank z := by
    rcases lt_trichotomy (rank s) (rank z) with lt|eq|gt
    · have le := Nat.mul_le_mul_right width (Nat.succ_le_of_lt lt)
      rw [Nat.succ_mul] at le
      omega
    · exact eq
    · have le := Nat.mul_le_mul_right width (Nat.succ_le_of_lt gt)
      rw [Nat.succ_mul] at le
      omega
  rw [same] at off
  refine ⟨same_bank.mp ?_,rank_inj (Space.global.inj (congrArg Addr.space eq)),
    rank_inj same,Fin.ext (Nat.add_left_cancel off)⟩
  simp [addr,bankName] at name
  unfold dataBank
  split_ifs at name <;> first | contradiction | omega

end VeriTile.Bench.T03.RoundOrder.Grid
