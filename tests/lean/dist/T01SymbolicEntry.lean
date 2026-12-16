import bench.dist.tutorials.T01.Proofs.Symbolic.Source

/-! #1809. Exercise the first source cut of the repaired K1 kernel at
two host configurations. These are preparation checks before scheduling. -/

namespace VeriTile.Tests.T01SymbolicEntry
open VeriTile.Bench.T01.Fixed VeriTile.Bench.T01.Symbolic

/-- In the two-rank configuration, producer 0 on rank 1 waits for the
initial empty signal on rank 0. Its last strided item is 2016. -/
theorem two_rank_producer :
    let q : CTA signedCfg := (⟨1, by decide⟩, 0)
    itemOf q 126 = 2016 ∧ iterCount q = 127 ∧ (destRank q).val = 0 ∧
    ∃ ev code nx, (body 2 1).start.prepare (launchArgs .eq 2 1 0)
        ((hostState signedCfg).view (ctaAgent q)) = some ⟨⟨ev, code⟩, some nx⟩ ∧
        nx.1.head.event = firstWait .eq 0 0 0 ∧ LiveRegs q 0 ev := by
  let q : CTA signedCfg := (⟨1, by decide⟩, 0)
  obtain ⟨ev, code, hit, _, live, _⟩ := entry_prepare .eq q (hostState signedCfg) rfl
  exact ⟨by decide, by decide, by decide, ev, code, _, hit, by rfl', live⟩

/-- With three ranks and 2049 items, rank 1's producer and rank 2's
consumer both index item 2048 as their last item. The first wait
of that consumer targets full generation zero. -/
theorem three_rank_consumer :
    let p : CTA threeCfg := (⟨1, by decide⟩, 0)
    let q : CTA threeCfg := (⟨2, by decide⟩, 16)
    (destRank p).val = 2 ∧ (destRank (g := threeCfg) (q.1, 0)).val = 0 ∧
    itemOf p 128 = 2048 ∧ iterCount p = 129 ∧
    itemOf q 512 = 2048 ∧ iterCount q = 513 ∧
    ∃ ev code nx, (body 3 2).start.prepare (launchArgs .ge 3 2 16)
        ((hostState threeCfg).view (ctaAgent q)) = some ⟨⟨ev, code⟩, some nx⟩ ∧
        nx.1.head.event = firstWait .ge 2 0 1 ∧ LiveRegs q 0 ev := by
  let q : CTA threeCfg := (⟨2, by decide⟩, 16)
  obtain ⟨ev, code, hit, _, live, _⟩ := entry_prepare .ge q (hostState threeCfg) rfl
  exact ⟨by decide, by decide, by decide, by decide, by decide, by decide,
    ev, code, _, hit, by rfl', live⟩

#axiomsClean two_rank_producer
#print_trust_assumptions two_rank_producer
#axiomsClean three_rank_consumer
#print_trust_assumptions three_rank_consumer
end VeriTile.Tests.T01SymbolicEntry
