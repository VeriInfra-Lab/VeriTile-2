import bench.dist.tutorials.T05.Proofs.PhysicalRuns

/-! Address-indexed race freedom for the default-grid T05 payload. Synchronization
edges only inspect segment owners and writes. A read added by the source descriptor
can conflict with a physical host copy, whose publication precedes this CTA. -/
namespace VeriTile.Bench.T05.Aligned.Physical
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
private def syncOccurrence : Occurrence → Occurrence
  | .segment a _ w => .segment a ∅ w
  | o => o
private theorem event (o : Occurrence) : (syncOccurrence o).event? = o.event? := by cases o <;> rfl
private theorem prog (o : Occurrence) : (syncOccurrence o).program? = o.program? := by cases o <;> rfl
private theorem onlyAdds (o : Occurrence) (c : Counter) :
    (syncOccurrence o).onlyAddsTo c = o.onlyAddsTo c := by cases o <;> rfl
private theorem delivered (o : Occurrence) (a : Agent) (t : Transfer) (i : Nat) :
    syncOccurrence o = .delivered a t i ↔ o = .delivered a t i := by cases o <;> simp [syncOccurrence]
private theorem extends_sync (o : Occurrence) (c : Counter) :
    (syncOccurrence o).extendsRelease c ↔ o.extendsRelease c := by
  cases o with
  | segment a rd wr =>
    cases c with
    | word q =>
      constructor <;> intro H k m acc w <;> cases k <;> first | exact absurd w (by decide) |
        (cases m <;> exact H _ _ acc w)
    | _ => rfl
  | issued | delivered => rfl
/-- Both conditions on the occurrences strictly between two positions survive `syncOccurrence`. -/
private theorem between {P : Occurrence → Prop} (inv : ∀ o, P (syncOccurrence o) ↔ P o)
    (h : History) (i j : Nat) :
    (∀ k x, i < k → k < j → (h.map syncOccurrence)[k]? = some x → P x) ↔
      (∀ k x, i < k → k < j → h[k]? = some x → P x) := by
  constructor
  · intro H k x lo hi atX
    exact (inv x).mp (H k _ lo hi (by simp [List.getElem?_map,atX]))
  · intro H k y lo hi atY
    rw [List.getElem?_map] at atY
    obtain ⟨x,atX,rfl⟩ := Option.map_eq_some_iff.mp atY
    exact (inv x).mpr (H k x lo hi atX)
private theorem indexed (h : History) (i : Nat) :
    ((h.map syncOccurrence)[i]? >>= Occurrence.event?) = (h[i]? >>= Occurrence.event?) := by
  rw [List.getElem?_map]; cases h[i]? <;> simp [event]
private theorem trace (h : History) :
    (h.map syncOccurrence).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  induction h with
  | nil => rfl
  | cons a t ih => simp [List.filterMap_cons,event,ih]
private theorem readsFrom (h : History) (i j : Nat) (c : Counter) :
    ReadsFrom (h.map syncOccurrence) i j c ↔ ReadsFrom h i j c := by
  unfold ReadsFrom
  rw [between (fun o => extends_sync o c)]
private theorem roundEdge (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    RoundEdge l (h.map syncOccurrence) p i j ↔ RoundEdge l h p i j := by
  simp only [RoundEdge,indexed,← List.map_take,trace,List.mem_map,forall_exists_index,
    and_imp,forall_apply_eq_imp_iff₂,event]
private theorem countingEdge (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    CountingEdge l (h.map syncOccurrence) p i j ↔ CountingEdge l h p i j := by
  simp only [CountingEdge,indexed]
  constructor <;> rintro ⟨a,e,b,c,amount,m,cmp,n,m',lt,src,bump,dst,cmpOk,notBarrier,adds,pairs⟩ <;>
    refine ⟨a,e,b,c,amount,m,cmp,n,m',lt,src,bump,dst,cmpOk,notBarrier,?_,pairs⟩
  · exact (between (fun o => Iff.of_eq (onlyAdds o c)) h i j).mp adds
  · exact (between (fun o => Iff.of_eq (onlyAdds o c)) h i j).mpr adds
private theorem barrierEdge (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    BarrierCompletionEdge l (h.map syncOccurrence) p i j ↔ BarrierCompletionEdge l h p i j := by
  simp only [BarrierCompletionEdge,indexed,roundEdge]
  simp only [List.getElem?_map,Option.map_eq_some_iff,delivered,exists_eq_right]
private theorem programIndexed (h : History) (i : Nat) :
    ((h.map syncOccurrence)[i]? >>= Occurrence.program?) = (h[i]? >>= Occurrence.program?) := by
  rw [List.getElem?_map]; cases h[i]? <;> simp [prog]
private theorem quietEdge (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    QuietCompletionEdge l (h.map syncOccurrence) p i j ↔ QuietCompletionEdge l h p i j := by
  simp only [QuietCompletionEdge,indexed,programIndexed,countingEdge,readsFrom]
  simp only [List.getElem?_map,Option.map_eq_some_iff,delivered,exists_eq_right]
private theorem direct (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    DirectHB l (h.map syncOccurrence) p i j ↔ DirectHB l h p i j := by
  simp only [DirectHB,List.getElem?_map,Option.map_eq_some_iff,
    roundEdge,countingEdge,readsFrom,barrierEdge,quietEdge]
  constructor
  · rintro ⟨_,_,⟨x,hx,rfl⟩,⟨y,hy,rfl⟩,le,edge⟩
    exact ⟨x,y,hx,hy,le,by simpa only [prog,event,delivered] using edge⟩
  · rintro ⟨x,y,hx,hy,le,edge⟩
    exact ⟨_,_,⟨x,hx,rfl⟩,⟨y,hy,rfl⟩,le,by simpa only [prog,event,delivered] using edge⟩
private theorem hb_sync (l : Launch Nat) (h : History) (p : Addr) (i j : Nat) :
    HB l (h.map syncOccurrence) p i j ↔ HB l h p i j := by
  constructor
  · exact Relation.TransGen.mono fun _ _ edge => (direct ..).mp edge
  · exact Relation.TransGen.mono fun _ _ edge => (direct ..).mpr edge

/-- S4 synchronization edges depend on writes and events. Both histories
may record distinct source reads for a segment with the same writes and owner. -/
private theorem transfer_hb {h h' : History} {p : Addr} {i j n lanes rows cols : Nat} {w : CellWrites}
    (matched : h.map syncOccurrence = h'.map syncOccurrence)
    (edge : HB (launch Bool.true n lanes rows cols w) h p i j) :
    HB (physicalLaunch n lanes rows cols w) h' p i j := by
  apply (hb_sync _ _ _ _ _).mp
  rw [← matched]
  exact (hb_sync _ _ _ _ _).mpr edge


open VeriTile.Tests.E2ReadsFromDetermined
open private rowStart colStart columns grid_pos row_start_lt owns_lane from
  bench.dist.tutorials.T05.Proofs.AlignedFootprint
open private Race.classified Race.zone from tests.lean.dist.Tutorial05Race
private theorem tile_reads_nonempty {n rows cols : Nat} (r : Fin n) (b : Fin (tiles rows cols)) :
    (@readsOf n rows cols r b).Nonempty := by
  have h := Nat.mod_lt b.val (grid_pos b.isLt)
  have cj : colStart cols b < cols := by dsimp [colStart,columns] at *; omega
  have ri := row_start_lt b.isLt
  let u : Coordinate rows cols := (⟨_,ri⟩,⟨_,cj⟩)
  refine ⟨_,u,r,?_,rfl⟩
  simpa [u] using owns_lane (rows := rows) (cols := cols) (pid := b.val) (0 : Fin 256)
    (0 : Fin 64) (by simpa using ri) (by simpa using cj)

private theorem descriptor_region {n rows cols : Nat} {r : Fin n} {b : Fin (tiles rows cols)}
    {p : Addr} (hit : p ∈ descriptorReads r rows cols b) : p.region = "scatter" := by
  obtain ⟨q,_,i,j,_,rfl⟩ := hit
  rfl

/-- On the original pilot every write to a physical scatter address is its host copy. -/
private theorem scatter_writer {n lanes rows cols : Nat} {w : CellWrites}
    {initial : DistState} {cs f} (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) cs f)
    {i : Nat} {o : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (pos : f.history[i]? = some o) (hit : o.access p k m) (write : k.writes = Bool.true)
    (reg : p.region = "scatter") :
    ∃ (src : Fin n) (rd wr : Set Addr), o = .segment (Stream.host src) rd wr ∧ p ∈ wr := by
  have c := Race.classified run pos hit
  rw [reg] at c
  dsimp only [Race.zone] at c
  simp at c
  cases c with
  | copy src rd wr own _ => exact ⟨src,rd,wr,rfl,own⟩
  | read => cases write

private theorem pair_sync {a b : Occurrence} (rel : Pair n rows cols a b) :
    syncOccurrence a = syncOccurrence b := by cases rel <;> rfl
private theorem hist_sync {h h' : History} (rel : List.Forall₂ (Pair n rows cols) h h') :
    h.map syncOccurrence = h'.map syncOccurrence := by
  induction rel with
  | nil => rfl
  | cons pair _ ih => simp [pair_sync pair,ih]

private theorem paired_at {h h' : History} (rel : List.Forall₂ (Pair n rows cols) h h')
    {i : Nat} {y : Occurrence} (atY : h'[i]? = some y) :
    ∃ x, h[i]? = some x ∧ Pair n rows cols x y := by
  induction rel generalizing i with
  | nil => simp at atY
  | cons pair _ ih => cases i with
    | zero => cases atY; exact ⟨_,rfl,pair⟩
    | succ i => exact ih atY

private theorem owner_pair {a b : Occurrence} (h : Pair n rows cols a b) : a.owner = b.owner := by cases h <;> rfl
/-- A write in the widened history is already a write in the pilot. -/
private theorem pair_write {a b : Occurrence} (h : Pair n rows cols a b) {p k m}
    (write : k.writes = Bool.true) (hit : b.access p k m) : a.access p k m := by
  cases h with
  | same => exact hit
  | payload => cases k <;> cases m <;> first | exact hit | cases write

private theorem extra_load {a b : Occurrence} {p k m} (rel : Pair n rows cols a b)
    (hit : b.access p k m) (newHit : ¬a.access p k m) :
    k = .load ∧ ∃ (r : Fin n) (pid : Fin (tiles rows cols)),
      a = .segment (Stream.tile r pid) (@readsOf n rows cols r pid) (@writesOf n rows cols r pid) ∧
      p ∈ descriptorReads r rows cols pid := by
  cases rel with
  | same => contradiction
  | payload r pid =>
    cases k <;> cases m <;> first | exact False.elim (newHit hit) | exact ⟨rfl,r,pid,rfl,hit⟩

private theorem original_order {n lanes rows cols : Nat} {w : CellWrites}
    {initial : DistState} {x : RankTensor n (Fin (n*rows) × Fin cols)} {cs f}
    (init : Initial x initial) (fits : n ≤ lanes) (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) cs f)
    {i j : Nat} {writer reader : Occurrence} {p k m}
    (atW : f.history[i]? = some writer) (atR : f.history[j]? = some reader)
    (writes : k.writes = Bool.true) (wr : writer.access p k m)
    (extra : ∃ (r : Fin n) (b : Fin (tiles rows cols)),
      reader = .segment (Stream.tile r b) (@readsOf n rows cols r b) (@writesOf n rows cols r b) ∧
      p ∈ descriptorReads r rows cols b) : HB (launch Bool.true n lanes rows cols w) f.history p i j := by
  obtain ⟨r,b,rfl,hit⟩ := extra
  obtain ⟨src,rd,wr',rfl,hp⟩ := scatter_writer run atW wr writes (descriptor_region hit)
  obtain ⟨_,nonempty⟩ := tile_reads_nonempty r b
  apply scatterHB init fits run src r b i j _ _ _ _ p atW atR
  · exact copy_write_position run src atW hp
  · exact tile_read_position run r b atR nonempty

/-- Any matched source history is race-free, including a prefix ending before
all CTAs finish. Extra processor reads can conflict only with the host copy,
whose publication precedes the tile under the address-indexed S4 relation. -/
theorem matched_history_race_free {n lanes rows cols : Nat} {w : CellWrites}
    {initial : DistState} {x : RankTensor n (Fin (n*rows) × Fin cols)} {cs f}
    (init : Initial x initial) (fits : n ≤ lanes) (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial initial) cs f)
    {history : History} (matched : List.Forall₂ (Pair n rows cols) f.history history) :
    ¬ DataRace (physicalLaunch n lanes rows cols w) history := by
  rintro ⟨i,j,ax,ay,p,k,k',m,m',lt,hx,hy,hitX,hitY,writes,nonatomic,noHB⟩
  obtain ⟨ox,px,relX⟩ := paired_at matched hx
  obtain ⟨oy,py,relY⟩ := paired_at matched hy
  have sync := hist_sync matched
  by_cases xOld : ox.access p k m
  · by_cases yOld : oy.access p k' m'
    · apply race_free init fits w cs f run
      refine ⟨i,j,ox,oy,p,k,k',m,m',lt,px,py,xOld,yOld,writes,?_,?_⟩
      · simpa only [owner_pair relX,owner_pair relY] using nonatomic
      · exact fun edge => noHB (transfer_hb sync edge)
    · obtain ⟨rfl,extra⟩ := extra_load relY hitY yOld
      have store : k.writes = Bool.true := writes.resolve_right (by decide)
      exact noHB (transfer_hb sync (original_order init fits run px py store xOld extra))
  · obtain ⟨rfl,extra⟩ := extra_load relX hitX xOld
    have store : k'.writes = Bool.true := writes.resolve_left (by decide)
    have backward := original_order init fits run py px store (pair_write relY store hitY) extra
    exact (Nat.lt_asymm lt backward.lt)

/-- Data-race freedom for every run from the source-footprint launch's own
initial configuration, including unfinished prefixes and partial row tiles. -/
theorem race_free {n lanes rows cols : Nat} {w : CellWrites} {initial : DistState}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} (init : Initial x initial) (fits : n ≤ lanes) :
    DRF (physicalLaunch n lanes rows cols w) initial := by
  intro cs phys run
  obtain ⟨old,pilot,paired⟩ := run_to_pilot run
  exact matched_history_race_free init fits pilot paired.hist

#axiomsClean race_free
#print_trust_assumptions race_free
#axiomsClean matched_history_race_free
#print_trust_assumptions matched_history_race_free

end VeriTile.Bench.T05.Aligned.Physical
