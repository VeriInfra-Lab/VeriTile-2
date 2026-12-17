import bench.dist.tutorials.T06.Proofs.Nodes.Release
import bench.dist.tutorials.T06.Proofs.Nodes.Segments

/-! #1860. On a fresh marker the destination's proxy orders each
incoming K12 delivery before the actual K13 or K14 reader segment. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private agentEvents from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

theorem marker_updates
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) {o : Occurrence} (mem : o ∈ f.history) :
    o.extendsRelease (.word (marker r)) := by
  cases o with
  | segment a R W =>
    have away : marker r ∉ W := by
      rcases classify_segment run mem with ⟨_,rfl⟩ | ⟨q,pid,_,_,_,rfl⟩
      · exact fun h => h
      · exact writes_ne_marker tma q r rows cols pid
    intro k m hacc hwr
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes, away] at hacc hwr
  | delivered a t start =>
    obtain ⟨q,off,rfl,rfl⟩ := origin run mem
    intro k m hacc _
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff q off (rows * cols) k (marker r) m).mp hacc
    exact ((by decide : ("T06.final.stream" : Triton.RegionName) ≠ "p2p") (congrArg Addr.region hp)).elim
  | issued a e =>
    have ev : e.event ∈ agentEvents a f.history :=
      List.mem_filterMap.mpr ⟨_,mem,by simp⟩
    have hm := (agentEvents_prefix run a).subset ev
    have act : isActive N L tma rows cols a = Bool.true := by
      cases ha : isActive N L tma rows cols a
      · rw [script_inactive tma rows cols a ha] at hm; contradiction
      · rfl
    intro k m hacc hwr
    rcases active_cases act with ⟨q,rfl⟩ | ⟨q,pid,hp,hl,rfl⟩ | ⟨q,rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn q] at hm
        simp only [List.mem_append, issue_iff, List.mem_singleton] at hm
        rcases hm with ⟨off, tx⟩ | aq
        · change (k,marker r,m) ∈ e.event.accesses at hacc
          rw [tx] at hacc
          obtain ⟨_, _, j, addr⟩ := (initiate_accesses_iff q off (rows * cols) k (marker r) m).mp hacc
          exact ((by decide : ("T06.final.stream" : Triton.RegionName) ≠ "rs_per_node") (congrArg Addr.region addr)).elim
        · simp [Occurrence.access, aq, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, _, _⟩ := hacc; cases hwr
      · rw [script_sender_zero tma rows cols (by omega) q, issue_iff] at hm
        obtain ⟨off,hm⟩ := hm
        change (k,marker r,m) ∈ e.event.accesses at hacc
        rw [hm] at hacc
        obtain ⟨_, _, j, addr⟩ := (initiate_accesses_iff q off (rows * cols) k (marker r) m).mp hacc
        exact ((by decide : ("T06.final.stream" : Triton.RegionName) ≠ "rs_per_node") (congrArg Addr.region addr)).elim
    · rw [script_reader_pos tma rows cols q hp hl, List.mem_singleton] at hm
      simp [Occurrence.access, hm, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
      obtain ⟨rfl, _, _⟩ := hacc; cases hwr
    · rw [script_proxy] at hm
      rcases List.mem_append.mp hm with hw | ht
      · obtain ⟨q,_,eq⟩ := List.mem_map.mp hw
        simp [Occurrence.access, ← eq, waitFor, Event.accesses] at hacc
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
        rcases ht with ha | hg | hr
        · simp [Occurrence.access, ha, arrive, Event.accesses, Bump.accesses] at hacc
        · simp [Occurrence.access, hg, waitAll, Event.accesses] at hacc
        · simp [Occurrence.access, hr, book, CurrentStreamOrder.Bookkeeping.release,
            Event.accesses, Bump.accesses] at hacc
          obtain ⟨rfl, _, rfl⟩ := hacc
          exact ⟨rfl, .gpu, .release, rfl⟩

theorem marker_hb
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (r : Fin (N*L)) (pid : Nat) {p : Addr} {i j : Nat} (lt : i < j)
    (rel : f.history[i]? = some (released tma rows cols r))
    (acq : f.history[j]? = some (acquired tma rows cols r pid)) :
    HB (launch N L tma rows cols w) f.history p i j := by
  refine SyncEdge.hb_of_readsFrom
    (rel := (proxy tma rows cols r.val, (book tma rows cols r).release))
    (acq := (Readers.actor r pid, (book tma rows cols r).acquire))
    (c := .word (marker r)) (m := .atomic .gpu .release) ?_ ?_ ?_ rfl ?_
  · exact ⟨.word (marker r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
      ⟨rfl, rfl, rfl, rfl⟩⟩
  · simp [rel, Occurrence.event?, released, release]
  · simp [acq, Occurrence.event?, acquired, acquire]
  · exact ⟨lt, fun k o _ _ hko => marker_updates run r (List.mem_of_getElem? hko),
      by simp [Counter.IsBarrier]⟩

theorem delivery_hb_reader
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0)
    {k : Nat} {a : Agent} {R W : Set Addr} (hit : f.history[k]? = some (.segment a R W))
    (active : ¬ (R = ∅ ∧ W = ∅)) (pos : 0 < rows * cols) (src : Fin (N*L)) (off : Fin (N-1)) :
    ∃ (r : Fin (N*L)) (pid d ticket : Nat), pid < numReaders tma rows cols ∧
      a = Readers.actor r pid ∧ R = Readers.reads r (rows*cols) ∧
      W = Readers.writes tma r rows cols pid ∧
      f.history[d]? = some (.delivered (Nodes.sender src)
        (Nodes.packet src off (rows * cols)) ticket) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch N L tma rows cols w) f.history p d k := by
  obtain ⟨r,pid,hl,rfl,hr,hw,j,lt,acq⟩ := segment_after_acquire run hit active
  obtain ⟨i, prior, rel⟩ := marker_precedes run r (fresh r) pid j acq
  obtain ⟨d,ticket,dh,_⟩ := delivery_hb_release run r src off (p := marker r) rfl rel
  refine ⟨r,pid,d,ticket,hl,rfl,hr,hw,dh,?_⟩
  intro p hp
  obtain ⟨d',t',dh',edge⟩ := delivery_hb_release run r src off hp rel
  have eq : d = d' := by
    rcases lt_trichotomy d d' with x | x | x
    · exact (no_second_delivery run _ pos x dh dh').elim
    · exact x
    · exact (no_second_delivery run _ pos x dh' dh).elim
  subst d'
  exact (edge.trans (marker_hb run r pid prior rel acq)).tail ⟨_,_,acq,hit,lt,Or.inl ⟨_,rfl,rfl⟩⟩

/-- Each packet precedes a specific reader at every nonempty
shard size, even when that CTA writes no output cell. -/
theorem reader_order
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0)
    (pos : 0 < rows * cols) (r : Fin (N*L)) (pid : Nat) {k : Nat}
    (hit : f.history[k]? = some (readerOcc tma rows cols pid r)) (src : Fin (N*L)) (off : Fin (N-1)) :
    ∃ d ticket : Nat,
      f.history[d]? = some (.delivered (Nodes.sender src)
        (Nodes.packet src off (rows * cols)) ticket) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch N L tma rows cols w) f.history p d k := by
  have active : ¬ (Readers.reads r (rows * cols) = ∅ ∧ Readers.writes tma r rows cols pid = ∅) := by
    intro empty
    have mem : (⟨.global r.val, "p2p", 0⟩ : Addr) ∈ Readers.reads r (rows * cols) :=
      ⟨rfl,rfl,Nat.mul_pos (Nat.zero_lt_of_lt (node r).isLt) pos⟩
    rw [empty.1] at mem
    exact mem
  obtain ⟨q,j,d,ticket,_,eq,_,_,delivered,edge⟩ := delivery_hb_reader run fresh hit active pos src off
  obtain ⟨rfl,rfl⟩ := actor_inj eq
  exact ⟨d,ticket,delivered,edge⟩

end

#axiomsClean marker_updates
/--
info: Trust assumptions used by marker_updates:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_updates

#axiomsClean marker_hb
/--
info: Trust assumptions used by marker_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_hb

#axiomsClean delivery_hb_reader
/--
info: Trust assumptions used by delivery_hb_reader:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_hb_reader

#axiomsClean reader_order
/--
info: Trust assumptions used by reader_order:
  none
-/
#guard_msgs in
#print_trust_assumptions reader_order

end VeriTile.Bench.T06.Nodes.Grid
