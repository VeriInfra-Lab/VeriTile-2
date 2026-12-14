import bench.dist.tutorials.T03.Proofs.HostOverlapCursor

/-! Unsigned #1433. Decode the physical S4 log and pending packets at the
two adjacent host calls. With at most two calls a physical bank is not
reused. The proofs never require a global rendezvous between calls. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

theorem adjacent {q t : Fin rounds} (small : rounds ≤ 2) (same : flagBank q = flagBank t) :
    q = t := by
  apply Fin.ext
  unfold flagBank at same
  omega

theorem active_emit {a pc σ h t k}
    (ev : ((launch n l rounds k4 width threads reach w).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ ∃ i : Role n l rounds threads, a = actor k4 i ∧ h ∈ emits k4 width i := by
  by_cases yes : ∃ i : Role n l rounds threads, actor k4 i = a
  · simp only [launch,script,roleOf,dif_pos yes,Option.map_some,Option.bind] at ev
    cases pos : (emits k4 width yes.choose)[pc]? with
    | none => rw [pos] at ev; cases ev
    | some x =>
      rw [pos] at ev; cases ev
      exact ⟨rfl,yes.choose,yes.choose_spec.symm,List.mem_of_getElem? pos⟩
  · simp [launch,script,roleOf,yes] at ev

theorem pending_packet
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {o} (mem : o ∈ f.pending) :
    ∃ q : Fin rounds, ∃ p : Pair n l, o.owner = sender k4 q p ∧ o.transfer = packet k4 width q p := by
  obtain ⟨a,pc,σ,h,t,k,code,x,hx,owner,ev⟩ := run.pending_within o mem
  obtain ⟨rfl,i,_,inList⟩ := active_emit code
  cases List.mem_singleton.mp hx
  obtain ⟨q,p,_,who,same⟩ := emits_contains_packet inList ev
  exact ⟨q,p,owner.symm.trans who,same⟩

theorem waiting_script
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {a h t k} (at_ : f.pc a = some (.waiting h t k)) :
    t = [] ∧ ∃ i : Role n l rounds threads, a = actor k4 i ∧ h ∈ emits k4 width i := by
  let P (s : Config Nat) := s.pc a = some (.waiting h t k) →
    t = [] ∧ ∃ i : Role n l rounds threads, a = actor k4 i ∧ h ∈ emits k4 width i
  have go {u v ds} (r : Run (launch n l rounds k4 width threads reach w) u ds v)
      (inv : P u) : P v := by
    induction r with
    | nil => exact inv
    | cons st _ ih =>
      apply ih
      intro hit
      cases st with
      | @segment b pc seg mem =>
        by_cases same : a = b
        · subst same
          simp only [Function.update_self] at hit
          cases ev : ((launch n l rounds k4 width threads reach w).program a).next pc _ with
          | finish => rw [ev] at hit; cases hit
          | emitGroup =>
            rw [ev] at hit; cases hit
            exact active_emit ev
        · exact inv (by simpa only [Function.update_of_ne same] using hit)
      | @fire b =>
        by_cases same : a = b
        · subst same; simp at hit
        · exact inv (by simpa only [Function.update_of_ne same] using hit)
      | deliver => exact inv hit
  exact go run (by simp [P,Launch.initial,launch]) at_

theorem run_snoc {P} {l : Launch P} {s u v cs d}
    (r : Run l s cs u) (st : step l u d v) : Run l s (cs ++ [d]) v := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons h _ ih => exact .cons h (ih st)

private theorem transfer_frame (w : CellWrites) (s : DistState) (p : Addr)
    (xs : List (Addr × MemCell)) (avoid : ∀ v, (p,v) ∉ xs) :
    (xs.foldl (fun acc (q,v) => w.put acc q v) s).cell p = s.cell p := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    rcases x with ⟨q,v⟩
    rw [List.foldl_cons, ih _ (fun v h => avoid v (.tail _ h))]
    exact w.read_other _ _ _ _ (by intro eq; subst q; exact avoid v (.head _))

def PacketCell (p : Addr) :=
  p.region.name = "flag0" ∨ p.region.name = "flag1" ∨ p.region.name = "buf0" ∨ p.region.name = "buf1"

theorem word_packet (q : Fin rounds) (p : Pair n l) : PacketCell (word q p) := by
  unfold PacketCell word bankName
  split_ifs <;> simp

theorem addr_packet (width : Nat) (q : Fin rounds) (r d : PE n l) (i : Nat) :
    PacketCell (addr width q r d i) := by
  unfold PacketCell addr bankName
  split_ifs <;> simp

private def auxiliary (e : Event) := match e with
  | .bump b => ∀ p, b.counter = Counter.word p → ¬ PacketCell p
  | .wait .. | .initiate .. => True
  | _ => False

private theorem control_only {i : Role n l rounds threads} {x}
    (hit : x ∈ emits k4 width i) : auxiliary x.event := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at hit
  all_goals
    split_ifs at hit <;> simp at hit
    repeat' first | (rcases hit with hit|hit) | (subst x)
    all_goals simp [auxiliary,release,ctaEntry,ctaExit,threadEntry,threadExit,pollEv,
      PacketCell,hostWord,perCta]

theorem fire_frame {i : Role n l rounds threads} {x s mem pending v} (hit : x ∈ emits k4 width i)
    (fire : Fire (launch n l rounds k4 width threads reach w) s x mem pending v)
    {p} (ok : PacketCell p) : mem.cell p = s.mem.cell p := by
  have aux := control_only hit
  cases fire with
  | load | fence | wait | initiate => rfl
  | store | update => cases aux
  | discardAdd a q value mode =>
    apply CellWrites.read_other
    exact fun eq => aux p (congrArg Counter.word eq.symm) ok
  | bump a b old read =>
    unfold bumpMem
    split
    · rename_i q eq
      apply CellWrites.read_other
      exact fun same => aux p (eq.trans (congrArg Counter.word same.symm)) ok
    · rfl

theorem delivery_signal {k4 : Bool} {q t : Fin rounds} {p b : Pair n l}
    (small : rounds ≤ 2) {s : Machine} {o : Outstanding} {z old}
    (tr : o.transfer = packet k4 width t b) (bound : o.transfer.completion = some z) :
    (deliverMemory w s o z old).cell (word q p) =
      if t = q ∧ b = p then .of .nat (count q) else s.mem.cell (word q p) := by
  rw [tr] at bound
  cases bound
  by_cases same : t = q ∧ b = p
  · obtain ⟨rfl,rfl⟩ := same
    simp [deliverMemory,bumpMem,signal,SignalOp.apply,CellWrites.read_same]
  rw [if_neg same]
  have ne : word q p ≠ word t b := by
    intro eq
    obtain ⟨bank,rfl⟩ := word_inj eq
    exact same ⟨(adjacent small bank).symm,rfl⟩
  simp only [deliverMemory,bumpMem,signal]
  rw [CellWrites.read_other _ _ _ _ _ ne]
  apply transfer_frame
  intro v hit
  have dst_ := (List.of_mem_zip hit).1
  rw [tr] at dst_
  obtain ⟨j,_,eq⟩ := List.mem_map.mp dst_
  exact word_ne_addr q t p _ j _ _ eq.symm

theorem fire_single {l : Launch Nat} {a s h z vs}
    (grp : FireGroup l a s [h] z vs) :
    ∃ v, Fire l s h z.mem z.pending v ∧ z.history = s.history ++ [.issued a h] := by
  cases grp with
  | cons _ _ _ fire rest => cases rest; exact ⟨_,fire,rfl⟩

theorem delivery_frame {k4 : Bool} {t : Fin rounds} {b : Pair n l}
    {s : Machine} {o : Outstanding} {z old} {p : Addr} (off : ¬ PacketCell p)
    (tr : o.transfer = packet k4 width t b) (bound : o.transfer.completion = some z) :
    (deliverMemory w s o z old).cell p = s.mem.cell p := by
  rw [tr] at bound
  cases bound
  simp only [deliverMemory,bumpMem,signal]
  rw [CellWrites.read_other _ _ _ _ _ (show p ≠ word t b from
    fun eq => off (eq.symm ▸ word_packet t b))]
  apply transfer_frame
  intro v hit
  have mem := (List.of_mem_zip hit).1
  rw [tr] at mem
  obtain ⟨j,_,eq⟩ := List.mem_map.mp mem
  exact off (eq ▸ addr_packet width t (dst b) (src b) j)

theorem signal_status
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l) :
    f.mem.cell (word q p) = if published k4 width q p f.history then
        .of .nat (count q) else m.cell (word q p) := by
  let model := launch n l rounds k4 width threads reach w
  let ok (v : Config Nat) := v.mem.cell (word q p) = if published k4 width q p v.history then
      .of .nat (count q) else m.cell (word q p)
  have go {s u ps ds} (seen : Run model (model.initial m) ps s)
      (r : Run model s ds u) (inv : ok s) : ok u := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      unfold ok at inv ⊢
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        rw [code] at success
        change some old.mem = some mem at success
        cases success
        simpa [published] using inv
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,_,valid⟩ := waiting_script seen pos
        obtain ⟨v,fire,hist⟩ := fire_single grp
        have frame := fire_frame valid fire (word_packet q p)
        simpa [frame,hist,published] using inv
      | @deliver pre post o z value eq bound =>
        obtain ⟨t,b,actor_,tr⟩ := pending_packet seen (o:=o) (by rw [eq]; simp)
        have next : published k4 width q p
            (old.history ++ [.delivered o.owner o.transfer o.start]) ↔
            published k4 width q p old.history ∨ (t = q ∧ b = p) := by
          constructor
          · rintro ⟨k,hk⟩
            rcases List.mem_append.mp hk with h|h
            · exact .inl ⟨k,h⟩
            obtain ⟨_,pkt,_⟩ := Occurrence.delivered.inj (List.mem_singleton.mp h)
            exact .inr (packet_inj (tr.symm.trans pkt.symm))
          · rintro (⟨k,hk⟩|⟨rfl,rfl⟩)
            · exact ⟨_,List.mem_append_left _ hk⟩
            · exact ⟨_,List.mem_append_right _ (by rw [actor_,tr]; exact .head _)⟩
        simp only [next,delivery_signal (w:=model.cells) small tr bound]
        by_cases same : t = q ∧ b = p
        · simp [same]
        · simpa [same] using inv
  exact go (.nil _) run (by simp [model,ok,Launch.initial,published])

theorem eq_published
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l)
    (fresh : (m.cell (word q p)).readAs .nat ≠ some (count q))
    (hit : (f.mem.cell (word q p)).readAs .nat = some (count q)) :
    published k4 width q p f.history := by
  by_contra no
  rw [signal_status run small,if_neg no] at hit
  exact fresh hit

theorem published_word
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l)
    (hit : published k4 width q p f.history) :
    f.mem.cell (word q p) = .of .nat (count q) := by
  rw [signal_status run small,if_pos hit]

end VeriTile.Bench.T03.RoundOrder.Grid
