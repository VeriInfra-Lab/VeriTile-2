import bench.dist.tutorials.T06.Proofs.Nodes.Handoff

/-! #1860. A destination word identifies both the sender and its
remote offset. Delivery order is needed only for an actual memory access,
so the race-freedom theorem also covers empty shards. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.T06.WorldBarrier (arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy)
open private agentEvents from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {N L : Nat}

private inductive HistOcc (N L : Nat) (tma : Bool) (rows cols : Nat) : Occurrence → Prop where
  | idle (a : Agent) :
      HistOcc N L tma rows cols (.segment a ∅ ∅)
  | reader (r : Fin (N*L)) (pid : Nat) (hpid : pid < numReaders tma rows cols) :
      HistOcc N L tma rows cols (readerOcc tma rows cols pid r)
  | issued (a : Agent) (e : Event) (act : isActive N L tma rows cols a = Bool.true)
      (mem : e ∈ script N L tma rows cols a) :
      HistOcc N L tma rows cols (.issued a ⟨a, e, .noValue⟩)
  | delivered (r : Fin (N*L)) (off : Fin (N-1)) (start : Nat) :
      HistOcc N L tma rows cols (.delivered (Nodes.sender r) (Nodes.packet r off (rows * cols)) start)


private theorem classify_history {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (o : Occurrence) (h : o ∈ f.history) : HistOcc N L tma rows cols o := by
  cases o with
  | segment a R W =>
    rcases classify_segment run h with ⟨rfl,rfl⟩ | ⟨r,pid,hp,rfl,rfl,rfl⟩
    · exact .idle a
    · exact .reader r pid hp
  | delivered a t start =>
    obtain ⟨q,off,rfl,rfl⟩ := origin run h
    exact .delivered q off start
  | issued a e =>
    have ev : e.event ∈ agentEvents a f.history :=
      List.mem_filterMap.mpr ⟨_,h,by simp⟩
    have hm := (agentEvents_prefix run a).subset ev
    have act : isActive N L tma rows cols a = Bool.true := by
      cases ha : isActive N L tma rows cols a
      · rw [script_inactive tma rows cols a ha] at hm; contradiction
      · rfl
    rw [issued_shape run a e h]
    exact .issued a e.event act hm

private inductive AccessClass (N L : Nat) (tma : Bool) (rows cols : Nat)
    (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop where
  | marker (r : Fin (N*L)) (hp : p = marker r) (hown : o.owner.rankOf = r.val)
      (ord : MemOrder) (hm : m = .atomic .gpu ord)
  | srcRd (r : Fin (N*L)) (off : Fin (N-1)) (j : Fin (rows * cols)) (hp : p = Nodes.source r off (rows * cols) j) (hk : k = .load)
  | delWr (r : Fin (N*L)) (off : Fin (N-1)) (start : Nat) (j : Fin (rows * cols))
      (ho : o = .delivered (Nodes.sender r) (Nodes.packet r off (rows * cols)) start)
      (hp : p = Nodes.dest r off (rows * cols) j)
  | rdP2p (r : Fin (N*L)) (pid : Nat) (hpid : pid < numReaders tma rows cols)
      (ho : o = readerOcc tma rows cols pid r) (hp : p ∈ Readers.reads r (rows * cols))
      (hk : k = .load)
  | wrOut (r : Fin (N*L)) (pid : Nat) (hpid : pid < numReaders tma rows cols)
      (ho : o = readerOcc tma rows cols pid r) (hp : p ∈ Readers.writes tma r rows cols pid)

private theorem classify_access {tma rows cols o p k m}
    (hc : HistOcc N L tma rows cols o) (hacc : o.access p k m) :
    AccessClass N L tma rows cols o p k m := by
  cases hc with
  | idle => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | reader r pid hpid =>
    cases k <;> cases m <;> simp [readerOcc, Occurrence.access] at hacc
    · exact .rdP2p r pid hpid rfl hacc rfl
    · exact .wrOut r pid hpid rfl hacc
  | delivered r off start =>
    obtain ⟨_, _, j, hp⟩ := (complete_accesses_iff r off (rows * cols) k p m).mp hacc
    exact .delWr r off start j rfl hp
  | issued a e act mem =>
    rcases active_cases act with ⟨r, rfl⟩ | ⟨r, pid, hpos, hlt, rfl⟩ | ⟨r, rfl⟩
    · by_cases hn : 0 < numReaders tma rows cols
      · rw [script_sender_pos tma rows cols hn r] at mem
        simp only [List.mem_append, List.mem_singleton, issue_iff] at mem
        rcases mem with ⟨off,rfl⟩ | rfl
        · obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r off (rows * cols) k p m).mp hacc
          exact .srcRd r off j hp hk
        · simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
          obtain ⟨rfl, rfl, rfl⟩ := hacc
          exact .marker r rfl rfl .acquire rfl
      · rw [script_sender_zero tma rows cols (by omega) r, issue_iff] at mem
        obtain ⟨off,rfl⟩ := mem
        obtain ⟨hk, _, j, hp⟩ := (initiate_accesses_iff r off (rows * cols) k p m).mp hacc
        exact .srcRd r off j hp hk
    · rw [script_reader_pos tma rows cols r hpos hlt, List.mem_singleton] at mem
      subst mem
      simp [Occurrence.access, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc
      exact .marker r rfl rfl .acquire rfl
    · rw [script_proxy] at mem

      rcases List.mem_append.mp mem with hw | ht
      · obtain ⟨j,_,rfl⟩ := List.mem_map.mp hw
        simp [Occurrence.access, Event.accesses, waitFor] at hacc
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
        rcases ht with rfl | rfl | rfl
        · simp [Occurrence.access, Event.accesses, arrive, Bump.accesses] at hacc
        · simp [Occurrence.access, Event.accesses, waitAll] at hacc
        · simp [Occurrence.access, Event.accesses, book, CurrentStreamOrder.Bookkeeping.release,
            Bump.accesses] at hacc
          obtain ⟨rfl,rfl,rfl⟩ := hacc
          exact .marker r rfl rfl .release rfl

private theorem delivery_before_reader {tma rows cols w init cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0)
    {r src : Fin (N*L)} {off : Fin (N-1)} {pid i j ticket : Nat} (k : Fin (rows*cols))
    (delivery : f.history[i]? = some (.delivered (Nodes.sender src)
      (Nodes.packet src off (rows*cols)) ticket))
    (reader : f.history[j]? = some (readerOcc tma rows cols pid r))
    (mem : Nodes.dest src off (rows*cols) k ∈ Readers.reads r (rows*cols)) :
    HB (launch N L tma rows cols w) f.history (Nodes.dest src off (rows*cols) k) i j := by
  have pos := Nat.zero_lt_of_lt k.isLt
  obtain ⟨d,_,del,edge⟩ := reader_order run fresh pos r pid reader src off
  have eq : d = i := by
    rcases lt_trichotomy d i with lt | same | lt
    · exact (no_second_delivery run src pos lt del delivery).elim
    · exact same
    · exact (no_second_delivery run src pos lt delivery del).elim
  subst d
  exact edge _ mem.1

/-- Every reachable prefix is race-free for any shard size with fresh
private stream markers. No numerical or completion premise. -/
theorem whole_grid_drf {tma rows cols w init}
    (fresh : ∀ r : Fin (N*L), (init.cell (marker r)).readAs .nat = some 0) :
    DRF (launch N L tma rows cols w) init := by
  intro cs f run
  rintro ⟨i, j, x, y, p, k₁, k₂, m₁, m₂, hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩
  have cx := classify_access (classify_history run x (List.mem_of_getElem? hi)) hax
  have cy := classify_access (classify_history run y (List.mem_of_getElem? hj)) hay
  cases cx with
  | marker r₁ hp₁ hown₁ _ hm₁ =>
    subst hp₁; subst hm₁
    cases cy with
    | marker r₂ hp₂ hown₂ _ hm₂ =>
      subst hm₂
      have heq : r₁ = r₂ := marker_inj hp₂
      subst heq
      exact hnotAt ⟨hown₁.trans hown₂.symm, hown₁.trans hown₂.symm⟩
    | srcRd _ _ _ hp₂ _ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp₂)
    | delWr _ _ _ _ _ hp₂ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region hp₂)
    | rdP2p _ _ _ _ hp₂ _ =>
      exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut q pid _ _ hp₂ =>
      exact writes_ne_marker tma q r₁ rows cols pid hp₂
  | srcRd r₁ off₁ j₁ hp₁ hk₁ =>
    subst hp₁; subst hk₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ _ _ hk₂ => subst hk₂; simp [AccessKind.writes] at hwr
    | delWr _ _ _ _ _ hp₂ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region hp₂)
    | rdP2p _ _ _ _ hp₂ _ =>
      exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") hp₂.2.1
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("rs_per_node" : RegionName) ≠ "output") (congrArg Addr.region eq)
  | delWr r₁ off₁ st₁ j₁ ho₁ hp₁ =>
    subst ho₁; subst hp₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region hp₂)
    | srcRd _ _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (congrArg Addr.region hp₂)
    | delWr r₂ off₂ st₂ j₂ ho₂ hp₂ =>
      subst ho₂
      obtain ⟨rfl,rfl,_⟩ := dest_unique (i := j₁) (j := j₂) hp₂
      exact no_second_delivery run _ (Nat.zero_lt_of_lt j₁.isLt) hlt hi hj
    | rdP2p r₂ pid₂ _ ho₂ hp₂ _ =>
      subst ho₂
      exact hnotHB (delivery_before_reader run fresh j₁ hi hj hp₂)
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)
  | rdP2p r₁ pid₁ _ ho₁ hp₁ hk₁ =>
    subst ho₁; subst hk₁
    cases cy with
    | marker _ hp₂ _ _ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "T06.final.stream") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | srcRd _ _ _ hp₂ _ =>
      exact (by decide : ("p2p" : RegionName) ≠ "rs_per_node") (hp₁.2.1.symm.trans (congrArg Addr.region hp₂))
    | delWr r₂ off₂ st₂ j₂ ho₂ hp₂ =>
      subst ho₂; subst hp₂
      exact (Nat.not_lt_of_le (Nat.le_of_lt hlt)) (delivery_before_reader run fresh j₂ hj hi hp₁).lt
    | rdP2p _ _ _ _ _ hk₂ => subst hk₂; simp [AccessKind.writes] at hwr
    | wrOut _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₂
      exact (by decide : ("p2p" : RegionName) ≠ "output") (hp₁.2.1.symm.trans (congrArg Addr.region eq))
  | wrOut r₁ pid₁ _ ho₁ hp₁ =>
    subst ho₁
    cases cy with
    | marker q hp₂ _ _ _ =>
      exact writes_ne_marker tma r₁ q rows cols pid₁ (hp₂ ▸ hp₁)
    | srcRd _ _ _ hp₂ _ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "rs_per_node") ((congrArg Addr.region eq).symm.trans (congrArg Addr.region hp₂))
    | delWr _ _ _ _ _ hp₂ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "p2p") ((congrArg Addr.region eq).symm.trans (congrArg Addr.region hp₂))
    | rdP2p _ _ _ _ hp₂ _ =>
      obtain ⟨_, _, eq⟩ := hp₁
      exact (by decide : ("output" : RegionName) ≠ "p2p") ((congrArg Addr.region eq).symm.trans hp₂.2.1)
    | wrOut r₂ pid₂ _ ho₂ hp₂ =>
      subst ho₂
      obtain ⟨rfl, rfl⟩ := reader_writes_disjoint tma rows cols hp₁ hp₂
      have ne : ¬ (Readers.reads r₁ (rows*cols) = ∅ ∧ Readers.writes tma r₁ rows cols pid₁ = ∅) :=
        fun h => (Set.nonempty_iff_ne_empty.mp ⟨p,hp₁⟩) h.2
      exact (Nat.ne_of_lt hlt) (segment_unique run hi hj ne ne)

end

#axiomsClean classify_history
/--
info: Trust assumptions used by classify_history:
  none
-/
#guard_msgs in
#print_trust_assumptions classify_history

#axiomsClean classify_access
/--
info: Trust assumptions used by classify_access:
  none
-/
#guard_msgs in
#print_trust_assumptions classify_access

#axiomsClean delivery_before_reader
/--
info: Trust assumptions used by delivery_before_reader:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_before_reader

#axiomsClean whole_grid_drf
/--
info: Trust assumptions used by whole_grid_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_drf

end VeriTile.Bench.T06.Nodes.Grid
