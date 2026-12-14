import bench.dist.tutorials.T03.Proofs.HostPacketPending
import bench.dist.tutorials.T03.Proofs.HostRacePoll

/-! Unsigned #1433. Physical value invariant for K3 and K4, two adjacent
calls. A blocking relay captures data only after the actual thread-zero
acquire. The direct NBI carries no snapshot and reads the invariant self
slice at the time of delivery. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open Classical

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat} {x : Source n l width}

/-- The host copy has seeded this call's source slice, for every rank. -/
def Sources (rounds : Nat) (x : Source n l width) (m : DistState) : Prop :=
  ∀ (q : Fin rounds) (s : PE n l) (i : Fin width),
    m.cell (addr width q s s i) = byteCell (x (dataBank q) s i)

private def value (x : Source n l width) (q : Fin rounds) (s : PE n l) (j : Nat) : MemCell :=
  if h : j < width then byteCell (x (dataBank q) s ⟨j,h⟩) else byteCell 0

def cellsOf (x : Source n l width) (q : Fin rounds) (s : PE n l) :=
  (List.range width).map (value x q s)

private theorem cells_of_slice (q : Fin rounds) (d s : PE n l)
    (h : ∀ i : Fin width, m.cell (addr width q d s i) = byteCell (x (dataBank q) s i)) :
    (payload width q d s).map m.cell = cellsOf x q s := by
  rw [payload,List.map_map]
  apply List.map_congr_left
  intro j hj
  exact (h ⟨j,List.mem_range.mp hj⟩).trans (by simp [value,List.mem_range.mp hj])

private theorem relay_acquired
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l)
    (sent : issued k4 width q p f.history)
    (h : src p ≠ issuer k4 p)
    (fresh : (m.cell (word q (firstHop k4 p h))).readAs .nat ≠ some (count q)) :
    published k4 width q (firstHop k4 p h) f.history := by
  let before := gate (sender k4 q p) q (issuer k4 p) ++ relay k4 q p
  have pre : before <+: emits k4 width (Role.put (threads:=threads) q p) :=
    ⟨_,rfl⟩
  rcases List.prefix_or_prefix_of_prefix pre (actual_prefix run (.put q p)) with ok|bad
  · apply poll_published run small q _ fresh (b:=sender k4 q p)
    exact (ok.map Emission.event).subset (by simp [before,relay,h])
  · have early := (bad.map Emission.event).subset sent
    simp only [before,gate,relay,dif_pos h] at early
    split at early <;> simp [pollEv] at early

private theorem zip_same {α β γ : Type} (xs : List α) (f : α → β) (g : α → γ) :
    (xs.map f).zip (xs.map g) = xs.map fun i => (f i,g i) := by
  induction xs <;> simp_all

private theorem put_payload (w : CellWrites) (x : Source n l width) {q t : Fin rounds}
    {p : Pair n l} {d s : PE n l} {i : Fin width} (small : rounds ≤ 2) (xs : List Nat)
    (bounds : ∀ j ∈ xs, j < width) (m : DistState) :
    (xs.foldl (fun acc j => w.put acc (addr width t (dst p) (src p) j)
      (value x t (src p) j)) m).cell (addr width q d s i) =
      if t = q ∧ dst p = d ∧ src p = s ∧ i.val ∈ xs then byteCell (x (dataBank q) s i)
      else m.cell (addr width q d s i) := by
  induction xs generalizing m with
  | nil => simp
  | cons j xs ih =>
    rw [List.foldl_cons,ih (fun k hk => bounds _ (.tail _ hk))]
    by_cases eq : addr width q d s i = addr width t (dst p) (src p) j
    · obtain ⟨bank,rfl,rfl,pos⟩ := addr_inj (j:=⟨j,bounds _ (.head _)⟩) eq
      obtain rfl := adjacent small bank
      have same : j = i.val := (congrArg Fin.val pos).symm
      subst j
      simp [CellWrites.read_same,value]
    · rw [CellWrites.read_other _ _ _ _ _ eq]
      have off : ¬ (t = q ∧ dst p = d ∧ src p = s ∧ i.val = j) := by
        rintro ⟨rfl,rfl,rfl,rfl⟩; exact eq rfl
      simp only [List.mem_cons]
      split_ifs <;> grind

private theorem delivery_value {q t : Fin rounds} {p : Pair n l} {d s : PE n l}
    {i : Fin width} (small : rounds ≤ 2) {u : Machine} {o : Outstanding} {z old}
    (srcs : Sources rounds x u.mem)
    (tr : o.transfer = packet k4 width t p) (bound : o.transfer.completion = some z)
    (saved : o.values = if nbi k4 p then none else some (cellsOf x t (src p))) :
    (deliverMemory w u o z old).cell (addr width q d s i) =
      if t = q ∧ dst p = d ∧ src p = s then byteCell (x (dataBank q) s i)
      else u.mem.cell (addr width q d s i) := by
  rw [tr] at bound
  cases bound
  have data : o.values.getD (o.transfer.src.map u.mem.cell) = cellsOf x t (src p) := by
    rw [saved,tr]
    split
    · rename_i direct
      simp only [packet,nbi_direct direct,Option.getD_none]
      exact cells_of_slice _ _ _ (srcs _ _)
    · rfl
  simp only [deliverMemory,bumpMem,signal,data]
  rw [CellWrites.read_other _ _ _ _ _ (Ne.symm (word_ne_addr t q p _ i d s)),tr]
  simp only [packet,payload,cellsOf,zip_same,List.foldl_map]
  simpa using put_payload (q:=q) (t:=t) (p:=p) (d:=d) (s:=s) (i:=i) w x small
    (List.range width) (fun _ h => List.mem_range.mp h) u.mem

/-- On any prefix, the initial self bytes survive and every released
destination slice already has the exact signed-byte encoding. Each
outstanding transfer carries the snapshot required by its mode. -/
structure BytesAt (k4 : Bool) (rounds : Nat) (x : Source n l width) (s : Machine) : Prop where
  stable : Sources rounds x s.mem
  visible : ∀ (q : Fin rounds) (p : Pair n l), published k4 width q p s.history →
    ∀ i : Fin width, s.mem.cell (addr width q (dst p) (src p) i) = byteCell (x (dataBank q) (src p) i)
  saved : ∀ o ∈ s.pending, ∀ (q : Fin rounds) (p : Pair n l),
    o.transfer = packet k4 width q p →
    o.values = if nbi k4 p then none else some (cellsOf x q (src p))

private theorem fire_origin {l : Launch Nat} {s x mem os v} (fire : Fire l s x mem os v)
    {o} (hm : o ∈ os) : o ∈ s.pending ∨ (x.event = .initiate o.transfer ∧
      o.values = if o.transfer.nbi then none else some (o.transfer.src.map s.mem.cell)) := by
  cases fire <;> try exact .inl hm
  rcases List.mem_cons.mp hm with rfl|before
  · exact .inr ⟨rfl,rfl⟩
  · exact .inl before

theorem packet_values
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (init : Sources rounds x m)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q)) :
    BytesAt k4 rounds x f.toMachine := by
  let model := launch n l rounds k4 width threads reach w
  have go {s u ps ds} (seen : Run model (model.initial m) ps s)
      (r : Run model s ds u) (inv : BytesAt k4 rounds x s.toMachine) :
      BytesAt k4 rounds x u.toMachine := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have after := run_snoc seen st
      apply ih after
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        rw [code] at success
        change some old.mem = some mem at success
        cases success
        exact ⟨inv.stable,fun q p hit => inv.visible q p (by simpa [published] using hit),inv.saved⟩
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,actor_,valid⟩ := waiting_script seen pos
        obtain ⟨v,fire,hist⟩ := fire_single grp
        change BytesAt k4 rounds x final
        constructor
        · intro q s j
          rw [fire_frame valid fire (addr_packet ..)]
          exact inv.stable q s j
        · intro q p hit j
          rw [fire_frame valid fire (addr_packet ..)]
          exact inv.visible q p (by simpa [hist,published] using hit) j
        · intro o mem q p tr
          rcases fire_origin fire mem with before|⟨ev,stored⟩
          · exact inv.saved _ before q p tr
          rw [tr] at ev stored
          have role := role_packet valid ev
          subst i
          have sent : issued k4 width q p final.history := by
            rw [hist]
            apply List.mem_map.mpr
            refine ⟨_,actual_mem_iff.mpr ?_,ev⟩
            rw [actor_]
            exact List.mem_append_right _ (.head _)
          have slice : ∀ j : Fin width, old.mem.cell (addr width q (issuer k4 p) (src p) j) =
              byteCell (x (dataBank q) (src p) j) := by
            by_cases direct : src p = issuer k4 p
            · rw [← direct]
              exact inv.stable q (src p)
            · have earlier := relay_acquired after small q p sent direct (fresh _ _)
              apply inv.visible q (firstHop k4 p direct)
              simpa [hist,published] using earlier
          rw [stored]
          simp only [packet,cells_of_slice _ _ _ slice]
      | @deliver pre post o z oldValue eq bound =>
        have mem : o ∈ old.pending := by rw [eq]; simp
        obtain ⟨t,b,_,tr⟩ := pending_packet seen mem
        have saved := inv.saved o mem t b tr
        constructor
        · intro q d j
          rw [delivery_value (w:=model.cells) small inv.stable tr bound saved]
          rw [if_neg (fun h => b.property (h.2.2.trans h.2.1.symm))]
          exact inv.stable q d j
        · intro q p hit j
          rw [delivery_value (w:=model.cells) small inv.stable tr bound saved]
          split
          · rfl
          · rename_i different
            obtain ⟨k,hk⟩ := hit
            rcases List.mem_append.mp hk with before|new
            · exact inv.visible q p ⟨k,before⟩ j
            obtain ⟨_,pkt,_⟩ := Occurrence.delivered.inj (List.mem_singleton.mp new)
            obtain ⟨rfl,rfl⟩ := packet_inj (tr.symm.trans pkt.symm)
            exact (different ⟨rfl,rfl,rfl⟩).elim
        · intro a belongs
          apply inv.saved
          rw [eq]
          rcases List.mem_append.mp belongs with first|second
          · exact List.mem_append_left _ first
          · exact List.mem_append_right _ (.tail _ second)
  exact go (.nil _) run ⟨init,by simp [model,Launch.initial,published],by simp [model,Launch.initial]⟩

theorem complete_published
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (done : Complete f) (q : Fin rounds) (p : Pair n l) :
    published k4 width q p f.history := by
  have sent : issued k4 width q p f.history := by
    rcases actual_cursor run (.put q p) with ⟨_,hist⟩|⟨_,_,_,pos|⟨_,_,pos⟩⟩
    · change actual (sender k4 q p) f.history = _ at hist
      simp [issued,hist,emits]
    all_goals rw [done.1 _] at pos; cases pos
  by_contra no
  obtain ⟨o,mem,_,tr⟩ := pending_of_issued run q p sent no
  have unbound := done.2 _ mem
  rw [tr] at unbound
  cases unbound

/-- Every successful S4 completion contains S7's all-gather result
in each physical data bank. The two calls can overlap across PEs. -/
theorem gathered
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (init : Sources rounds x m)
    (fresh : ∀ (q : Fin rounds) (p : Pair n l), (m.cell (word q p)).readAs .nat ≠ some (count q))
    (done : Complete f) (q : Fin rounds) (d r : Fin (n*l)) (i : Fin width) :
    ((f.mem.cell (addr width q (finProdFinEquiv.symm d) (finProdFinEquiv.symm r) i)).readAs .int).map
      (fun z => (z : ℝ)) = some (allGather (tensor (input x q)) d (finProdFinEquiv (r,i),())) := by
  have inv := packet_values run small init fresh
  rw [allGather_apply]
  by_cases self : finProdFinEquiv.symm r = finProdFinEquiv.symm d
  · rw [← self,inv.stable q _ i]
    rfl
  let p : Pair n l := ⟨(finProdFinEquiv.symm r,finProdFinEquiv.symm d),self⟩
  have hit := inv.visible q p (complete_published run done q p) i
  change f.mem.cell (addr width q (finProdFinEquiv.symm d) (finProdFinEquiv.symm r) i) = _ at hit
  rw [hit]
  rfl

#axiomsClean packet_values
#print_trust_assumptions packet_values
#axiomsClean complete_published
#print_trust_assumptions complete_published
#axiomsClean gathered
#print_trust_assumptions gathered

end VeriTile.Bench.T03.RoundOrder.Grid
