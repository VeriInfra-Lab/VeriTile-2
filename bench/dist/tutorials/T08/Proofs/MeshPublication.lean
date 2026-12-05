import bench.dist.tutorials.T08.Proofs.ProducerRun
import bench.dist.tutorials.T08.Proofs.PublicationFootprint
import bench.dist.tutorials.T08.Proofs.MeshHandoff

namespace VeriTile.Bench.T08.K19Repair.MeshPublication
open VeriTile.Triton VeriTile.Dist PublicationFootprint Scheduled
noncomputable section

private theorem sound (q : Bool) : (storeSegment q).FootprintSound :=
  Segment.ofStmts_footprintSound ⟨0,[pidFor q]⟩ [outputStore]

private theorem outside {q σ} (h : Live (σ.view (actor q)) q) (p : Addr)
    (diff : p.region ≠ "c") : p ∉ (storeSegment q).writes σ := by
  intro mem
  obtain ⟨_,_,rfl⟩ := (writes_iff h).1 mem
  exact diff rfl

private theorem accessible {q σ} (h : Live (σ.view (actor q)) q) :
    ∀ p ∈ (storeSegment q).reads σ ∪ (storeSegment q).writes σ,
      AccessibleAt (fun _ => Bool.false) (actor q) p := by
  intro p hp
  rw [reads_empty,Set.empty_union] at hp
  obtain ⟨_,_,rfl⟩ := (writes_iff h).1 hp
  exact ⟨trivial,Or.inl rfl⟩

private theorem carry {s t : DistState} {q} {values : Tile .bf16 [128,256]}
    (h : (s.view (actor q)).regs = (t.view (actor q)).regs)
    (live : Live (s.view (actor q)) q) (v : (s.view (actor q)).regs .bf16 [128,256] "c" = some values) :
    Live (t.view (actor q)) q ∧ (t.view (actor q)).regs .bf16 [128,256] "c" = some values := by
  exact ⟨⟨h ▸ live.desc,h ▸ live.row,h ▸ live.col⟩,h ▸ v⟩

private theorem local_regs {a s t} (h : DistState.SameLocal a s t) :
    (s.view a).regs = (t.view a).regs := by
  unfold DistState.SameLocal at h
  have projected := congrArg BlockState.regs h
  exact projected

/-- The first BF16 datum of a live source tile after a physical store. -/
def firstValue (tile : Tile .bf16 [128,256]) : MemCell :=
  .of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (tile.data (0,0,PUnit.unit))))

/-- Six producer choices run the two full source stores from their live
post-cast registers and the two returning ADDs and conditional SET. The
resulting physical memory starts the seven consumer choices. The earlier
GEMM calculation and a peer DMA write are outside these cuts. -/
theorem scheduled_handoff (w : CellWrites) (q : Bool) (ambient : DistState)
    (values : Bool → Tile .bf16 [128,256])
    (zero : ambient.cell Overlap.counter = .of .nat 0)
    (fresh : (ambient.cell MeshHandoff.privateWord).readAs .nat = some 0) :
    let init := atStoreCut ambient values
    ∃ cs f ds g, cs.length = 6 ∧ Run (launch storeSegment w) ((launch storeSegment w).initial init) cs f ∧
      (∃ x, f.history[0]? = some x ∧ x.access (payload q) .store .plain) ∧
      HB (launch storeSegment w) f.history (payload q) 0 5 ∧
      (∃ x, f.history[2]? = some x ∧ x.access (payload (!q)) .store .plain) ∧
      HB (launch storeSegment w) f.history (payload (!q)) 2 5 ∧
      ds.length = 7 ∧ Run (MeshHandoff.launch w) ((MeshHandoff.launch w).initial f.mem) ds g ∧
      g.history[1]? = some (.issued MeshHandoff.waiter ⟨MeshHandoff.waiter,MeshHandoff.acquire,.noValue⟩) ∧
      g.history[5]? = some (.issued MeshHandoff.engine ⟨MeshHandoff.engine,MeshHandoff.book.acquire,.noValue⟩) ∧
      g.history[6]? = some (.segment MeshHandoff.engine {MeshHandoff.payload} ∅) ∧
      (∀ side, f.mem.cell (payload side) = firstValue (values side)) ∧
      g.mem.cell MeshHandoff.payload = firstValue (values Bool.false) ∧
      (Assumption.same_rank_current_stream_order MeshHandoff.use_ →
        HB (MeshHandoff.launch w) g.history MeshHandoff.payload 1 6) := by
  let init := atStoreCut ambient values
  obtain ⟨ha,va⟩ := cut_locals ambient values q
  obtain ⟨hb0,vb0⟩ := cut_locals ambient values (!q)
  obtain ⟨ma,first⟩ := runs ha (values q) va
  let m1 := counted w ma q
  have loc := ((sound q).confined init ma first).2 (actor (!q))
    (by cases q <;> decide) (by cases q <;> decide)
  have loc1 := w.local_frame ma Overlap.counter (transform (pidFor q) 0 (ma.cell Overlap.counter)) (actor (!q))
  have regs : (init.view (actor (!q))).regs = (m1.view (actor (!q))).regs :=
    (local_regs loc).trans (local_regs loc1)
  obtain ⟨hb,vb⟩ := carry regs hb0 vb0
  obtain ⟨mb,second⟩ := runs hb (values (!q)) vb
  have ca : ma.cell Overlap.counter = .of .nat 0 :=
    (Segment.frame (sound _) first (outside ha _ (by decide))).trans zero
  have cb : mb.cell Overlap.counter = .of .nat 1 := by
    rw [Segment.frame (sound _) second (outside hb _ (by decide))]
    simp only [m1,counted,w.read_same,ca,increment]
  obtain ⟨cs,f,steps,len,mem,hist⟩ := run_of_stores storeSegment w q init ma mb
    (fun _ => rfl) first second (accessible ha) (accessible hb) ca cb
  obtain ⟨wa,orderA,wb,orderB⟩ := stores_before_ready (launch storeSegment w) storeSegment q init m1
    (representative ha) (representative hb) (outside hb _ (by decide))
  have pub : (f.mem.cell MeshHandoff.ready).readAs .nat = some 1 := by
    rw [mem]; change ((w.put _ Overlap.ready _).cell Overlap.ready).readAs .nat = some 1
    rw [w.read_same]; rfl
  have mark : (f.mem.cell MeshHandoff.privateWord).readAs .nat = some 0 := by
    rw [mem,w.read_other _ _ _ _ (by decide : MeshHandoff.privateWord ≠ Overlap.ready)]
    simp only [counted,w.read_other _ _ _ _ (by decide : MeshHandoff.privateWord ≠ Overlap.counter)]
    rw [Segment.frame (sound _) second (outside hb _ (by decide))]
    simp only [m1,counted,w.read_other _ _ _ _ (by decide : MeshHandoff.privateWord ≠ Overlap.counter)]
    rw [Segment.frame (sound _) first (outside ha _ (by decide))]
    exact fresh
  obtain ⟨ds,g,dlen,run,acq,_,gate,read,keep,order⟩ := MeshHandoff.committed w f.mem mark pub
  have stored (side : Bool) : f.mem.cell (payload side) = firstValue (values side) := by
    have nr : payload side ≠ Overlap.ready := by cases side <;> decide
    have nc : payload side ≠ Overlap.counter := by cases side <;> decide
    rw [mem,w.read_other _ _ _ _ nr]
    simp only [counted,w.read_other _ _ _ _ nc]
    by_cases last : side = (!q)
    · subst side; exact written_value hb (values (!q)) vb second
    · have earlier : side = q := by cases side <;> cases q <;> simp_all
      subst side
      have untouched := other_absent hb
      simp only [Bool.not_not] at untouched
      rw [Segment.frame (sound _) second untouched]
      simp only [m1,counted,w.read_other _ _ _ _ nc]
      exact written_value ha (values q) va first
  exact ⟨cs,f,ds,g,len,steps,hist ▸ wa,hist ▸ orderA,hist ▸ wb,hist ▸ orderB,dlen,run,acq,gate,read,stored,keep.trans (stored Bool.false),order⟩

#axiomsClean scheduled_handoff
#print_trust_assumptions scheduled_handoff
end
end VeriTile.Bench.T08.K19Repair.MeshPublication
