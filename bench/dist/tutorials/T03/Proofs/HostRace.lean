import bench.dist.tutorials.T03.Proofs.HostRaceCount
import bench.dist.tutorials.T03.Proofs.HostRacePoll

/-! Unsigned #1433. Classify the actual accesses and order K4's relay load
after the completion that made its payload available. The two-bank bound
prevents aliasing between logical calls. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

namespace Race

private def atRank : Space → Nat
  | .global r => r
  | .shared c => c.rank
  | _ => 0

private inductive Site (n l rounds : Nat) (k4 : Bool) (width : Nat)
    (o : Occurrence) (z : Addr) (k : AccessKind) (mode : Mode) : Prop
  | marker (sep : ¬ PacketCell z) (rankEq : atRank z.space = o.owner.rankOf)
      (ord : MemOrder) (atom : mode = .atomic .gpu ord)
  | flag (q : Fin rounds) (p : Pair n l) (hz : z = word q p) (ord : MemOrder)
      (atom : mode = .shmem ord)
      (writer : k.writes = Bool.true → ∃ start, o = .delivered (sender k4 q p) (packet k4 width q p) start)
  | load (q : Fin rounds) (p : Pair n l) (i : Fin width)
      (hz : z = addr width q (issuer k4 p) (src p) i) (kind : k = .load)
      (relay : src p ≠ issuer k4 p → ∃ x, o = .issued (sender k4 q p) x ∧
        x.event = .initiate (packet k4 width q p))
  | store (q : Fin rounds) (p : Pair n l) (i : Fin width)
      (hz : z = addr width q (dst p) (src p) i)
      (start : Nat) (done : o = .delivered (sender k4 q p) (packet k4 width q p) start)

private theorem initiation (q : Fin rounds) (p : Pair n l) {z k mode}
    (hit : (k,z,mode) ∈ (Event.initiate (packet k4 width q p)).accesses) :
    Site n l rounds k4 width
      (.issued (sender k4 q p) ⟨sender k4 q p,.initiate (packet k4 width q p),.noValue⟩) z k mode := by
  simp only [Event.accesses] at hit
  split at hit
  · cases hit
  obtain ⟨_,mem,eq⟩ := List.mem_map.mp hit
  obtain ⟨i,lt,rfl⟩ := List.mem_map.mp mem
  cases eq
  exact .load q p ⟨i,List.mem_range.mp lt⟩ rfl rfl (fun _ => ⟨_,rfl,rfl⟩)

private theorem poll (a b : Agent) (q : Fin rounds) (p : Pair n l) {z k mode}
    (hit : (k,z,mode) ∈ (pollEv q p).accesses) :
    Site n l rounds k4 width (.issued a ⟨b,pollEv q p,.noValue⟩) z k mode := by
  simp [pollEv,Event.accesses] at hit
  obtain ⟨rfl,rfl,rfl⟩ := hit
  exact .flag q p rfl _ rfl (by intro h; cases h)

private theorem issued_site {i : Role n l rounds threads} {e z k mode}
    (mem : e ∈ emits k4 width i) (hit : (k,z,mode) ∈ e.event.accesses) :
    Site n l rounds k4 width (.issued (actor k4 i) e) z k mode := by
  cases i <;> simp only [emits,gate,relay,lanePoll] at mem
  all_goals
    split_ifs at mem <;> simp at mem
    repeat' first | (rcases mem with mem|mem) | (subst e)
    all_goals first
      | exact initiation _ _ hit
      | exact poll _ _ _ _ hit
      | simp [release,ctaEntry,ctaExit,threadEntry,threadExit,Event.accesses,Bump.accesses] at hit
    all_goals
      obtain ⟨_,rfl,rfl⟩ := hit
      exact .marker (by simp [PacketCell,hostWord,perCta]) rfl _ rfl

private theorem delivered_site (q : Fin rounds) (p : Pair n l) (start : Nat) {z k mode}
    (hit : (k,z,mode) ∈ (Event.complete (packet k4 width q p)).accesses) :
    Site n l rounds k4 width (.delivered (sender k4 q p) (packet k4 width q p) start) z k mode := by
  simp only [Event.accesses,List.mem_append] at hit
  rcases hit with (store|load)|flag
  · obtain ⟨_,mem,eq⟩ := List.mem_map.mp store
    obtain ⟨i,lt,rfl⟩ := List.mem_map.mp mem
    cases eq
    exact .store q p ⟨i,List.mem_range.mp lt⟩ rfl start rfl
  · split at load
    · rename_i nbi
      obtain ⟨_,mem,eq⟩ := List.mem_map.mp load
      obtain ⟨i,lt,rfl⟩ := List.mem_map.mp mem
      cases eq
      exact .load q p ⟨i,List.mem_range.mp lt⟩ rfl rfl
        (fun ne => (ne (nbi_direct nbi).symm).elim)
    · cases load
  · simp [packet,signal,Bump.accesses] at flag
    obtain ⟨_,rfl,rfl⟩ := flag
    exact .flag q p rfl _ rfl (fun _ => ⟨start,rfl⟩)

private theorem site
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {o z k mode} (mem : o ∈ f.history) (hit : o.access z k mode) :
    Site n l rounds k4 width o z k mode := by
  let model := launch n l rounds k4 width threads reach w
  let ok (h : History) := o ∈ h → Site n l rounds k4 width o z k mode
  have go {s u ps ds} (seen : Run model (model.initial m) ps s)
      (r : Run model s ds u) (inv : ok s.history) : ok u.history := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      have snoc (x : Occurrence) (add : o = x → Site n l rounds k4 width o z k mode) :
          ok (old.history ++ [x]) := by
        intro h
        exact (List.mem_append.mp h).elim inv (fun e => add (List.mem_singleton.mp e))
      cases st with
      | @segment a pc seg mem at_ code =>
        apply snoc
        intro eq
        subst o
        rw [code] at hit
        cases k <;> cases mode <;> simp [Occurrence.access,model,launch] at hit
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,rfl,valid⟩ := waiting_script seen pos
        cases grp with
        | cons _ _ _ fire rest =>
          cases rest
          apply snoc
          intro eq
          subst o
          exact issued_site valid hit
      | @deliver pre post x z value eq =>
        obtain ⟨q,p,who,tr⟩ := pending_packet seen (o:=x) (by rw [eq]; simp)
        apply snoc
        intro same
        subst o
        rw [who,tr] at hit ⊢
        exact delivered_site q p x.start hit
  exact go (.nil _) run (by simp [ok,model,Launch.initial]) mem

private theorem delivery_unique
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {q : Fin rounds} {p : Pair n l} {i j a b : Nat}
    (hi : f.history[i]? = some (.delivered (sender k4 q p) (packet k4 width q p) a))
    (hj : f.history[j]? = some (.delivered (sender k4 q p) (packet k4 width q p) b)) : i = j := by
  let t := packet k4 width q p
  let prop := fun y : Agent × Event => decide (y.2 = .complete t)
  have uniq (h : History) (count : (h.filterMap Occurrence.event?).countP prop ≤ 1)
      {u v : Nat} (hu : h[u]? = some (.delivered (sender k4 q p) t a))
      (hv : h[v]? = some (.delivered (sender k4 q p) t b)) : u = v := by
    induction h generalizing u v with
    | nil => simp at hu
    | cons x xs ih =>
      have pos {k : Nat} {z} (hit : xs[k]? = some (.delivered (sender k4 q p) t z)) :
          0 < (xs.filterMap Occurrence.event?).countP prop :=
        List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? hit,rfl⟩,by
          simp [prop]⟩
      cases u <;> cases v <;> simp only [List.getElem?_cons_zero,List.getElem?_cons_succ,
        Option.some.injEq] at hu hv
      · rfl
      · subst x; have := pos hv
        change ((sender k4 q p,.complete t) :: xs.filterMap Occurrence.event?).countP prop ≤ 1 at count
        rw [List.countP_cons] at count
        have hit : prop (sender k4 q p, .complete t) = Bool.true := by simp [prop]
        simp only [hit,if_true] at count
        omega
      · subst x; have := pos hu
        change ((sender k4 q p,.complete t) :: xs.filterMap Occurrence.event?).countP prop ≤ 1 at count
        rw [List.countP_cons] at count
        have hit : prop (sender k4 q p, .complete t) = Bool.true := by simp [prop]
        simp only [hit,if_true] at count
        omega
      · apply congrArg Nat.succ
        refine ih ?_ hu hv
        simp only [List.filterMap_cons] at count
        split at count
        · exact count
        · rw [List.countP_cons] at count; omega
  exact uniq _ (completed_once run q p) hi hj

private theorem flag_writer {q : Fin rounds} {p : Pair n l} {o k mode}
    (small : rounds ≤ 2) (info : Site n l rounds k4 width o (word q p) k mode)
    (writes : k.writes = Bool.true) :
    ∃ start, o = .delivered (sender k4 q p) (packet k4 width q p) start := by
  cases info with
  | marker sep => exact (sep (word_packet q p)).elim
  | flag t b eq _ _ writer =>
    obtain ⟨bank,rfl⟩ := word_inj eq
    cases adjacent small bank
    exact writer writes
  | load t b i eq | store t b i eq => exact (word_ne_addr _ _ _ _ _ _ _ eq).elim

private theorem earlier {o : Occurrence} {h : History} {j : Nat} (mem : o ∈ h.take j) :
    ∃ i : Nat, i < j ∧ h[i]? = some o := by
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp mem
  have lt := (List.getElem?_eq_some_iff.mp hi).choose
  rw [List.length_take] at lt
  have ij : i < j := by omega
  rw [List.getElem?_take_of_lt ij] at hi
  exact ⟨i,ij,hi⟩

private theorem read_flag
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) {q : Fin rounds} {p : Pair n l}
    (fresh : (m.cell (word q p)).readAs .nat ≠ some (count q))
    {i j a : Nat} {b x}
    (hi : f.history[i]? = some (.delivered (sender k4 q p) (packet k4 width q p) a))
    (hj : f.history[j]? = some (.issued b x)) (ev : x.event = pollEv q p) :
    ReadsFrom f.history i j (.word (word q p)) := by
  obtain ⟨_,mem⟩ := poll_earlier run small q p fresh hj ev
  obtain ⟨u,lt,hu⟩ := earlier mem
  cases delivery_unique run hi hu
  refine ⟨lt,?_,by simp [Counter.IsBarrier]⟩
  intro k o before _ hk kind mode hit writes
  obtain ⟨_,rfl⟩ := flag_writer small (site run (List.mem_of_getElem? hk) hit) writes
  exact (before.ne (delivery_unique run hi hk)).elim

private theorem earlier_part {xs ys rest tail : List Emission} {e x}
    (eq : xs ++ e :: rest = ys ++ x :: tail) (unique : ∀ x ∈ ys, x.event ≠ e.event) :
    ys <+: xs := by
  induction ys generalizing xs with
  | nil => simp
  | cons y ys ih =>
    have ne : e ≠ y := fun h => unique y (.head _) (congrArg Emission.event h.symm)
    cases xs with
    | nil => exact (ne (List.cons.inj eq).1).elim
    | cons x xs =>
      have head : x = y := (List.cons.inj eq).1
      obtain ⟨z,ez⟩ := ih (List.cons.inj eq).2 (fun e h => unique e (.tail _ h))
      exact ⟨z,by simp [head,ez]⟩

private theorem relay_before
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    {q : Fin rounds} {p : Pair n l} (ne : src p ≠ issuer k4 p) {j : Nat} {x}
    (hj : f.history[j]? = some (.issued (sender k4 q p) x))
    (ev : x.event = .initiate (packet k4 width q p)) :
    ∃ k : Nat, k < j ∧ f.history[k]? = some (.issued (sender k4 q p)
      ⟨.thread (senderCtaId k4 q p) 0 0, pollEv q (firstHop k4 p ne), .noValue⟩) := by
  obtain ⟨lt,heq⟩ := List.getElem?_eq_some_iff.mp hj
  have cut := List.take_append_drop j f.history
  rw [List.drop_eq_getElem_cons lt,heq] at cut
  obtain ⟨ys,eq⟩ := actual_prefix run (.put q p)
  conv at eq => lhs; lhs; rw [← cut]
  simp only [actor,actual,List.filterMap_append,List.filterMap_cons,
    ↓reduceIte,List.append_assoc,List.cons_append] at eq
  rw [emits] at eq
  have pref := earlier_part eq (by
    intro y hy
    simp only [gate,relay,dif_pos ne] at hy
    split_ifs at hy <;> simp at hy
    all_goals
      repeat' first | (rcases hy with hy|hy) | (subst y)
      all_goals simp [ev,pollEv])
  apply earlier
  apply actual_mem_iff.mp
  exact pref.subset (List.mem_append_right _ (by simp [relay,ne]))

private theorem relay_hb
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q))
    {q : Fin rounds} {p : Pair n l} (ne : src p ≠ issuer k4 p) {i j start : Nat} {x}
    (hi : f.history[i]? = some (.delivered (sender k4 q (firstHop k4 p ne))
      (packet k4 width q (firstHop k4 p ne)) start))
    (hj : f.history[j]? = some (.issued (sender k4 q p) x))
    (ev : x.event = .initiate (packet k4 width q p)) (u : Nat) :
    HB (launch n l rounds k4 width threads reach w) f.history
      (addr width q (issuer k4 p) (src p) u) i j := by
  obtain ⟨k,lt,hk⟩ := relay_before run ne hj ev
  have rf := read_flag run small (fresh _ _) hi hk rfl
  refine Relation.TransGen.trans (b:=k) ?_ (.single ⟨_,_,hk,hj,lt,.inl ⟨_,rfl,rfl⟩⟩)
  exact .single ⟨_,_,hi,hk,rf.1,.inr (.inr (.inr (.inl
    ⟨_,_,.word (word q (firstHop k4 p ne)),.shmem .release,rfl,rfl,rfl,rf,
      ⟨_,_,_,rfl,rfl,rfl,rfl,.inr rfl⟩⟩)))⟩

private theorem store_load
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q))
    {t q : Fin rounds} {b p : Pair n l} {i j start : Nat} {u v : Fin width} {y}
    (hi : f.history[i]? = some (.delivered (sender k4 t b) (packet k4 width t b) start))
    (hj : f.history[j]? = some y)
    (relay : src p ≠ issuer k4 p → ∃ x, y = .issued (sender k4 q p) x ∧
      x.event = .initiate (packet k4 width q p))
    (eq : addr width t (dst b) (src b) u = addr width q (issuer k4 p) (src p) v) :
    HB (launch n l rounds k4 width threads reach w) f.history
      (addr width q (issuer k4 p) (src p) v) i j := by
  obtain ⟨bank,d,s,_⟩ := addr_inj eq
  cases adjacent small bank
  have ne : src p ≠ issuer k4 p := fun h => b.property (s.trans (h.trans d.symm))
  have same : b = firstHop k4 p ne := pair_inj s d
  subst b
  obtain ⟨_,rfl,ev⟩ := relay ne
  exact relay_hb run small fresh ne hi hj ev _

private theorem no_race
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q)) :
    ¬ DataRace (launch n l rounds k4 width threads reach w) f.history := by
  rintro ⟨i,j,x,y,z,k,k',mode,mode',lt,hi,hj,hx,hy,writes,notAtomic,unordered⟩
  have left := site run (List.mem_of_getElem? hi) hx
  have right := site run (List.mem_of_getElem? hj) hy
  cases left with
  | marker sep rankEq ord atom =>
    cases right with
    | marker _ same _ other =>
      subst mode mode'
      exact notAtomic ⟨rankEq.symm.trans same,rankEq.symm.trans same⟩
    | flag q p hz => exact sep (hz.symm ▸ word_packet q p)
    | load q p u hz | store q p u hz => subst z; exact sep (addr_packet _ _ _ _ _)
  | flag q p hz ord atom =>
    subst z
    cases right with
    | marker sep => exact sep (word_packet q p)
    | flag _ _ _ _ other => subst mode mode'; exact notAtomic trivial
    | load _ _ _ eq | store _ _ _ eq => exact word_ne_addr _ _ _ _ _ _ _ eq
  | load q p u hz kind relay =>
    subst z
    cases right with
    | marker sep => exact sep (addr_packet _ _ _ _ _)
    | flag _ _ eq => exact word_ne_addr _ _ _ _ _ _ _ eq.symm
    | load _ _ _ _ other => simp [kind,other,AccessKind.writes] at writes
    | store t b v eq start done =>
      subst y
      exact lt.asymm (store_load run small fresh hj hi relay eq.symm).lt
  | store q p u hz start done =>
    subst z x
    cases right with
    | marker sep => exact sep (addr_packet _ _ _ _ _)
    | flag _ _ eq => exact word_ne_addr _ _ _ _ _ _ _ eq.symm
    | load t b v eq _ relay =>
      apply unordered
      rw [eq]
      exact store_load run small fresh hi hj relay eq
    | store t b v eq _ other =>
      subst y
      obtain ⟨bank,d,s,_⟩ := addr_inj eq
      cases adjacent small bank
      cases pair_inj s d
      exact lt.ne (delivery_unique run hi hj)

end Race

/-- All S4 prefixes of K3 or K4's communication launch are race-free
for up to two adjacent calls, at either reach. Flags must differ from
the expected count at launch. The result uses no fairness or completion
hypothesis and makes no claim about reuse of a bank in a third call. -/
theorem grid_drf
    (small : rounds ≤ 2)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q)) :
    DRF (launch n l rounds k4 width threads reach w) m :=
  fun _ _ run => Race.no_race run small fresh

#axiomsClean grid_drf
#print_trust_assumptions grid_drf

end VeriTile.Bench.T03.RoundOrder.Grid
