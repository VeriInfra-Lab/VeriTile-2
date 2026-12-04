import bench.dist.tutorials.T06.Proofs.WorldAcquires
import bench.dist.tutorials.T06.Proofs.FourCompletion
import bench.dist.tutorials.T06.Proofs.StreamJudgment

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 WorldBarrier
open private classifyAccess historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private onlyDelivery oldConflict from bench.dist.tutorials.T06.Proofs.StreamJudgment
open private additive_here from bench.dist.tutorials.T06.Proofs.BarrierOrder
open private fields from bench.dist.tutorials.T06.Proofs.BarrierSweep

private abbrev Phase (w : CellWrites) (init : DistState) (cs : Schedule) (s : Config Nat) :=
  Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s

private theorem releaseAccess {r : Fin 4} {p k m} (acc : (Occurrence.issued (proxy r) (release r)).access p k m) :
    p = marker r ∧ m = .atomic .gpu .release := by
  change (k,p,m) ∈ [(_,marker r,Mode.atomic .gpu .release)] at acc
  exact ⟨congrArg (fun t => t.2.1) (List.mem_singleton.mp acc),congrArg (fun t => t.2.2) (List.mem_singleton.mp acc)⟩

private theorem acquireAccess {r : Fin 4} {p k m} (acc : (Occurrence.issued (issuer r) (acquire r)).access p k m) :
    p = marker r ∧ m = .atomic .gpu .acquire := by
  change (k,p,m) ∈ [(_,marker r,Mode.atomic .gpu .acquire)] at acc
  exact ⟨congrArg (fun t => t.2.1) (List.mem_singleton.mp acc),congrArg (fun t => t.2.2) (List.mem_singleton.mp acc)⟩

private theorem tileAccess {r : Fin 4} {p k m} (acc : (FinalFour.occurrence r).access p k m) :
    p = FinalFour.slot r 0 ∨ p = FinalFour.slot r 1 ∨ p = FinalFour.output r := by
  cases k <;> cases m <;> simp_all [FinalFour.occurrence,Occurrence.access,FinalFour.reads,FinalFour.writes]
  tauto

private def Mark (r : Fin 4) (o : Occurrence) : Prop :=
  o = .issued (proxy r) (release r) ∨ o = .issued (issuer r) (acquire r)

private theorem markAccess {r o p k m} (mark : Mark r o) (access : Occurrence.access p o k m) :
    p = marker r ∧ ∃ ord, m = .atomic .gpu ord ∧ o.owner.rankOf = r := by
  rcases mark with rfl | rfl
  · obtain ⟨p,m⟩ := releaseAccess access
    exact ⟨p,_,m,rfl⟩
  · obtain ⟨p,m⟩ := acquireAccess access
    exact ⟨p,_,m,rfl⟩

private theorem markerRank {r q : Fin 4} (eq : marker r = marker q) : r = q := by
  apply Fin.ext
  exact congrArg (fun p => match p.space with | .global rank => rank | _ => 0) eq

private theorem tileRank {r : Fin 4} {p k m} (access : (FinalFour.occurrence r).access p k m) : p.space = .global r := by
  rcases tileAccess access with rfl | rfl | rfl <;> rfl

private theorem markerTile {r q k m} (access : (FinalFour.occurrence r).access (marker q) k m) : False := by
  rcases tileAccess access with h | h | h <;> first
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region h)
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region h)
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region h)

/-- The physical occurrences after the first publication and the two
same-rank stream positions required by each payload already present. -/
structure ReaderHistory (cut : Nat) (h : History) : Prop where
  classified : ∀ i o, cut ≤ i → h[i]? = some o → (∀ p k m, ¬Occurrence.access p o k m) ∨
    ∃ r : Fin 4, o = .issued (proxy r) (release r) ∨ o = .issued (issuer r) (acquire r) ∨ o = FinalFour.occurrence r
  tile : ∀ (r : Fin 4) (j : Nat), cut ≤ j → h[j]? = some (FinalFour.occurrence r) →
    ∃ (pub ac : Nat), cut ≤ pub ∧ pub < ac ∧ ac < j ∧ h[pub]? = some (.issued (proxy r) (release r)) ∧
      h[ac]? = some (.issued (issuer r) (acquire r))
  markerAdds : ∀ r i o, cut ≤ i → h[i]? = some o → o.onlyAddsTo (.word (marker r))

private theorem afterRace {tma : Bool} {w : CellWrites} {cut h} (tracks : ReaderHistory cut h)
    {i j : Nat} {x y : Occurrence} {p k k' m m'} (lo : cut ≤ i) (order : i < j)
    (l : h[i]? = some x) (r : h[j]? = some y) (ax : x.access p k m) (ay : y.access p k' m')
    (unpaired : ¬Mode.AtomicFor x.owner y.owner m m') (unordered : ¬HB (launch tma w) h p i j) : False := by
  have kind {idx o k m} (lower : cut ≤ idx) (loc : h[idx]? = some o) (a : Occurrence.access p o k m) :
      ∃ q, Mark q o ∨ o = FinalFour.occurrence q := by
    rcases tracks.classified idx o lower loc with none | ⟨q,rel | acq | tile⟩
    · exact (none _ _ _ a).elim
    · exact ⟨q,Or.inl (Or.inl rel)⟩
    · exact ⟨q,Or.inl (Or.inr acq)⟩
    · exact ⟨q,Or.inr tile⟩
  obtain ⟨a,am | rfl⟩ := kind lo l ax
  · obtain ⟨rfl,ao,rfl,ar⟩ := markAccess am ax
    obtain ⟨b,bm | rfl⟩ := kind (lo.trans order.le) r ay
    · obtain ⟨eq,bo,rfl,br⟩ := markAccess bm ay
      have same := markerRank eq
      exact unpaired ⟨ar.trans ((congrArg Fin.val same).trans br.symm),ar.trans ((congrArg Fin.val same).trans br.symm)⟩
    · exact markerTile ay
  · obtain ⟨b,bm | rfl⟩ := kind (lo.trans order.le) r ay
    · obtain ⟨rfl,_⟩ := markAccess bm ay; exact markerTile ax
    · have eq : a = b := Fin.ext (by simpa using (tileRank ax).symm.trans (tileRank ay))
      subst b
      exact unordered (.single ⟨_,_,l,r,order,Or.inl ⟨_,rfl,rfl⟩⟩)

private theorem oldMarker {w init cs s} {i : Nat} {x : Occurrence} {k m} (phase : Phase w init cs s) (rank : Fin 4)
    (seen : s.history[(i : Nat)]? = some x) (access : Occurrence.access (marker rank) x k m) : False := by
  rcases classifyAccess (historyHere phase x (List.mem_of_getElem? seen)) access with
    ⟨_,h,_⟩ | ⟨_,_,h,_⟩ <;> first
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region h)
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "rs_per_node") (congrArg Addr.region h)
    | exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region h)

private theorem transferToTile {tma : Bool} {w init cs s} {first : Fin 4} {ge : Nat} (phase : Phase w init cs s)
    (returned : s.history[ge]? = some (.issued (proxy first) ⟨proxy first,waitAll,.noValue⟩))
    {h more : History} (hist : h = s.history ++ more) (tracks : ReaderHistory s.history.length h)
    {i j : Nat} {x : Occurrence} {owner : Agent} (src : Fin 4)
    (seen : s.history[i]? = some x) (ev : x.event? = some (owner,.complete (transfer src)))
    (tile : h[j]? = some (FinalFour.occurrence (peer src))) (later : s.history.length ≤ j) :
    HB (launch tma w) h (dstOf src) i j := by
  obtain ⟨t,before,observed⟩ := acquires_before_any_ge4 phase first returned (peer src) src
  obtain ⟨d,a,n,dt,del,_,_⟩ := acquired_delivery phase src observed
  obtain rfl := onlyDelivery phase src seen del ev rfl
  have hi := (List.getElem?_eq_some_iff.mp del).1
  have ht := (List.getElem?_eq_some_iff.mp observed).1
  have atD : h[i]? = some (.delivered a (transfer src) n) := by rw [hist,List.getElem?_append_left hi]; exact del
  have atT : h[t]? = some (.issued (proxy (peer src)) ⟨proxy (peer src),waitFor src,.noValue⟩) := by
    rw [hist,List.getElem?_append_left ht]; exact observed
  obtain ⟨pub,ac,fromCut,pa,aj,publish,acquireAt⟩ := tracks.tile _ j later tile
  have pair : HB (launch tma w) h (dstOf src) i t := by
    apply CountingEdge.hb
    refine ⟨a,.complete (transfer src),proxy (peer src),.delivered (issuer src),1,.shmem .release,
      .ge,1,.shmem .acquire,dt,?_,(fields src).2.2.2,?_,Or.inl rfl,id,?_,⟨rfl,rfl,Or.inr rfl⟩⟩
    · rw [atD]; rfl
    · rw [atT]; rfl
    · intro k o _ lt atK
      rw [hist,List.getElem?_append_left (lt.trans ht)] at atK
      exact additive_here (historyHere phase o (List.mem_of_getElem? atK)) src
  have bridge : DirectHB (launch tma w) h (dstOf src) t pub :=
    ⟨_,_,atT,publish,ht.trans_le fromCut,Or.inl ⟨_,rfl,rfl⟩⟩
  have markerEdge : HB (launch tma w) h (dstOf src) pub ac := by
    apply CountingEdge.hb
    refine ⟨proxy (peer src),(release (peer src)).event,issuer (peer src),.word (marker (peer src)),
      1,.atomic .gpu .release,.ge,1,.atomic .gpu .acquire,pa,?_,rfl,?_,Or.inl rfl,
      by simp [Counter.IsBarrier],?_,?_⟩
    · rw [publish]; rfl
    · rw [acquireAt]; rfl
    · intro k o lower _ location; exact tracks.markerAdds _ k o (fromCut.trans lower.le) location
    · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires]; rfl
  exact ((pair.tail bridge).trans markerEdge).tail ⟨_,_,acquireAt,tile,aj,Or.inl ⟨_,rfl,rfl⟩⟩

/-- Race exclusion for any reachable history classified at its first private
marker publication. The four physical deliveries synchronize through the
corresponding destination proxy, irrespective of which proxy returned first. -/
theorem no_race_after_cut {tma : Bool} {w init cs s} {first : Fin 4} {ge : Nat} (phase : Phase w init cs s)
    (returned : s.history[ge]? = some (.issued (proxy first) ⟨proxy first,waitAll,.noValue⟩))
    {h more : History} (hist : h = s.history ++ more) (tracks : ReaderHistory s.history.length h) :
    ¬DataRace (launch tma w) h := by
  rintro ⟨i,j,x,y,p,k,k',m,m',lt,l,r,ax,ay,writes,unpaired,unordered⟩
  have old {n o} (bound : n < s.history.length) (seen : h[n]? = some o) : s.history[n]? = some o := by
    rwa [hist,List.getElem?_append_left bound] at seen
  by_cases early : j < s.history.length
  · exact oldConflict phase lt (old (lt.trans early) l) (old early r) ax ay writes
  by_cases past : i < s.history.length
  · have seen := old past l
    rcases tracks.classified j y (by omega) r with silent | ⟨q,rel | ac | tile⟩
    · exact silent _ _ _ ay
    · subst y; obtain ⟨rfl,_⟩ := releaseAccess ay; exact oldMarker phase q seen ax
    · subst y; obtain ⟨rfl,_⟩ := acquireAccess ay; exact oldMarker phase q seen ax
    · subst y
      rcases classifyAccess (historyHere phase x (List.mem_of_getElem? seen)) ax with ⟨a,rfl,_⟩ | ⟨a,b,rfl,ev⟩
      · rcases tileAccess ay with he | he | he <;> first
        | exact (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region he)
        | exact (by decide : ("rs_per_node" : RegionName) ≠ "output") (congrArg Addr.region he)
      · have eq : peer a = q := Fin.ext (by have he := tileRank ay; exact Space.global.inj he)
        subst q
        exact unordered (transferToTile phase returned hist tracks a seen ev r (by omega))
  exact afterRace tracks (by omega) lt l r ax ay unpaired unordered

#axiomsClean no_race_after_cut
#print_trust_assumptions no_race_after_cut

open private embed fired from bench.dist.tutorials.T06.Proofs.FourStream
open private suffix_history from bench.dist.tutorials.T06.Proofs.StreamPrefix

private theorem laterTyped {o : Occurrence} (allowed : Later o) :
    (∀ p k m, ¬o.access p k m) ∨
      ∃ r : Fin 4, o = .issued (proxy r) (release r) ∨ o = .issued (issuer r) (acquire r) ∨ o = FinalFour.occurrence r := by
  cases allowed with
  | idle => left; intro p k m; cases k <;> cases m <;> simp [Occurrence.access]
  | proxyWait r e quiet =>
    left
    rcases quiet with ⟨n,rfl⟩ | rfl | rfl <;> intro p k m <;>
      simp [Occurrence.access,Event.accesses,waitFor,WorldBarrier.arrive,waitAll,Bump.accesses]
  | publication r => exact Or.inr ⟨r,Or.inl rfl⟩
  | acquire r => exact Or.inr ⟨r,Or.inr (Or.inl rfl)⟩
  | tile r => exact Or.inr ⟨r,Or.inr (Or.inr rfl)⟩

private theorem laterAdd {o : Occurrence} (allowed : Later o) (r : Fin 4) :
    o.onlyAddsTo (.word (marker r)) := by
  cases allowed with
  | idle => intro p _; exact Set.notMem_empty p
  | proxyWait q e quiet =>
    rcases quiet with ⟨n,rfl⟩ | rfl | rfl <;>
      simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,waitFor,WorldBarrier.arrive,waitAll]
  | publication q => intro _; exact ⟨rfl,by intro eq; cases eq⟩
  | acquire q => trivial
  | tile q =>
    intro p eq
    obtain rfl := (Counter.word.inj eq).symm
    simp [FinalFour.writes]; intro same
    exact (by decide : ("T06.final.stream" : RegionName) ≠ "output") (congrArg Addr.region same)

/-- S4 race freedom on every finite interleaving of the common four-rank
K12 and final-reader launch, including paths in which one reader has
already written before a different rank returns from GE4. -/
theorem four_drf {tma : Bool} {w : CellWrites} {init : DistState} {v : Fin 4 → Word}
    (fresh : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (values : ∀ r, FinalFour.afterDelivery tma r init = some (v r)) : DRF (launch tma w) init := by
  intro cs f run
  obtain ⟨s,phase,rfl⟩ | ⟨pre,s,first,tail,i,phase,_,ret,_,suffix_⟩ := split_run fresh run
  · rintro ⟨i,j,x,y,p,k,k',m,m',lt,l,r,ax,ay,writes,_,_⟩
    exact oldConflict phase lt l r ax ay writes
  obtain ⟨tracked,typed⟩ := after_first tma v phase first ret fresh values suffix_
  obtain ⟨more,h⟩ := suffix_history suffix_
  have history : f.history = s.history ++ .issued (proxy first) (release first) :: more := by
    simpa [published,fired,embed,List.append_assoc] using h
  apply no_race_after_cut phase ret history
  refine ⟨fun j o low loc => laterTyped (typed j o low loc),?_,fun r j o low loc => laterAdd (typed j o low loc) r⟩
  intro r j _ atTile
  obtain ⟨_,pub,ac,pa,aj,rel,acq,_⟩ := observed_tile tracked r atTile
  exact ⟨pub,ac,release_in_suffix phase first r suffix_ rel,pa,aj,rel,acq⟩

#axiomsClean four_drf
#print_trust_assumptions four_drf

end VeriTile.Bench.T06.FourStream
