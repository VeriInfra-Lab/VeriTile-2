import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1593). Front-end admission tests for the TileScale E-TS5
noncoherent-load source restriction (`VeriTile/TileLang/DSL/NoncoherentCheck.lean`).

Tests quote the TileScale litmus kernels directly through `tilescale { ... }`
and verify both `Program.accepted` and `Program.noncoherentViolations` across
positive, negative, reverse, positional, remote-read, peer-copy, multimem,
dynamic-`nc`, and unresolved-buffer cases. -/
namespace VeriTile.Tests.TileScaleNoncoherentCheck
open Lean VeriTile.TileLang

/-! ## 1. Unmutated A07 baseline (`tests/dist_litmus/a07_queue_tail_release_acquire.py`) -/

private def a07Baseline : Program := tilescale {
  def queue_tail_release_acquire(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(data[0], v);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a07Baseline_accepted :
    a07Baseline.accepted = true ∧
    a07Baseline.noncoherentLoadsAccepted = true ∧
    a07Baseline.noncoherentViolations = [] ∧
    a07Baseline.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-! ## 2. Noncoherent-load mutant of A07 (`T.ld(data[0], v, nc=True)`) -/

private def a07NoncoherentMutant : Program := tilescale {
  def queue_tail_release_acquire(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(data[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a07NoncoherentMutant_rejected :
    a07NoncoherentMutant.accepted = false ∧
    a07NoncoherentMutant.noncoherentLoadsAccepted = false ∧
    a07NoncoherentMutant.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    a07NoncoherentMutant.checkNoncoherentLoads.isOk = false := by
  decide +kernel

/-! ## 3. LIT-a09 (`tests/dist_litmus/a09_nc_load_of_peer_written_word.py`) -/

private def a09Program : Program := tilescale {
  def nc_load_of_peer_written_word(): {
    @T.prim_func def main(
      word: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(word[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(word[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

private def a09CoherentControl : Program := tilescale {
  def nc_load_of_peer_written_word(): {
    @T.prim_func def main(
      word: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(word[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(word[0], v);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem a09_rejected_and_control_accepted :
    a09Program.accepted = false ∧
    a09Program.noncoherentLoadsAccepted = false ∧
    a09Program.noncoherentViolations =
      [⟨`main, some `word, true, false, .peerWrittenBuffer `T.st⟩] ∧
    a09CoherentControl.accepted = true ∧
    a09CoherentControl.noncoherentLoadsAccepted = true := by
  decide +kernel

/-! ## 4. Positive control (`nc=True` on read-only buffer not written by peer) -/

private def positiveReadonlyNc : Program := tilescale {
  def readonly_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      tail: T.Tensor((1,), "int32"),
      readonly: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1);
            T.st(tail[0], 1, scope="sys", sem="release", dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.wait_ge(tail[0], 1);
            T.ld(readonly[0], v, nc=True);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem positiveReadonlyNc_accepted :
    positiveReadonlyNc.accepted = true ∧
    positiveReadonlyNc.noncoherentLoadsAccepted = true ∧
    positiveReadonlyNc.noncoherentViolations = [] := by
  decide +kernel

/-! ## 5. Reverse control 1 (`nc=False` on peer-written `data`) -/

private def reverseNcFalse : Program := tilescale {
  def coherent_explicit_false(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=False);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem reverseNcFalse_accepted :
    reverseNcFalse.accepted = true ∧
    reverseNcFalse.noncoherentLoadsAccepted = true ∧
    reverseNcFalse.noncoherentViolations = [] := by
  decide +kernel

/-! ## 6. Reverse control 2 (local store only + local `nc=True` load) -/

private def reverseLocalWriteOmittedPe : Program := tilescale {
  def local_store_then_local_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        if T.get_thread_binding() == 0: {
          T.st(data[0], 42);
          v = T.alloc_var("int32");
          T.ld(data[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def reverseLocalWriteExplicitNegOne : Program := tilescale {
  def local_store_neg1_then_local_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        if T.get_thread_binding() == 0: {
          T.st(data[0], 42, dst_pe=-1);
          v = T.alloc_var("int32");
          T.ld(data[0], v, nc=True, src_pe=-1);
          out[0] = v
        }
      }
    };
    return main
  }
}

theorem reverseLocalWrite_accepted :
    reverseLocalWriteOmittedPe.accepted = true ∧
    reverseLocalWriteOmittedPe.noncoherentLoadsAccepted = true ∧
    reverseLocalWriteExplicitNegOne.accepted = true ∧
    reverseLocalWriteExplicitNegOne.noncoherentLoadsAccepted = true := by
  decide +kernel

/-! ## 7. Remote-read negative controls (`src_pe=0` with local writes) -/

private def remoteReadLocalStore : Program := tilescale {
  def remote_nc_load_of_local_st(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=True, src_pe=0);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

private def remoteReadSubscriptWrite : Program := tilescale {
  def remote_nc_load_of_subscript_assign(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            data[0] = 42
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=True, src_pe=0);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem remoteReadLocalWrite_rejected :
    remoteReadLocalStore.accepted = false ∧
    remoteReadLocalStore.noncoherentLoadsAccepted = false ∧
    remoteReadLocalStore.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `T.st⟩] ∧
    remoteReadSubscriptWrite.accepted = false ∧
    remoteReadSubscriptWrite.noncoherentLoadsAccepted = false ∧
    remoteReadSubscriptWrite.noncoherentViolations =
      [⟨`main, some `data, true, true, .remoteReadOfLocalWrite `subscript_assign⟩] := by
  decide +kernel

/-! ## 8. Peer `put_warp` / `put_block` negative controls and local `put_warp` control -/

private def peerPutWarpNc : Program := tilescale {
  def put_warp_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.put_warp(T.address_of(src[0]), T.address_of(ring[0]), 32, dst_pe=1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(ring[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def peerPutBlockNc : Program := tilescale {
  def put_block_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.put_block(src, ring, 32, 1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(ring[0], v, nc=True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def localPutWarpNc : Program := tilescale {
  def local_put_warp_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((32,), "int32"),
      ring: T.Tensor((32,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.put_warp(T.address_of(src[0]), T.address_of(ring[0]), 32, -1);
        v = T.alloc_var("int32");
        T.ld(ring[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

theorem putPeerAndLocal_checked :
    peerPutWarpNc.accepted = false ∧
    peerPutWarpNc.noncoherentLoadsAccepted = false ∧
    peerPutWarpNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.put_warp⟩] ∧
    peerPutBlockNc.accepted = false ∧
    peerPutBlockNc.noncoherentLoadsAccepted = false ∧
    peerPutBlockNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.put_block⟩] ∧
    localPutWarpNc.accepted = true ∧
    localPutWarpNc.noncoherentLoadsAccepted = true := by
  decide +kernel

/-! ## 9. Dynamic `nc` negative control (`nc=flag` on peer-written `data`) -/

private def dynamicNcOnPeerWrite : Program := tilescale {
  def dynamic_nc_load(flag): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if T.get_thread_binding() == 0: {
          if rank == 0: {
            T.st(data[0], 42, dst_pe=1)
          } else: {
            v = T.alloc_var("int32");
            T.ld(data[0], v, nc=flag);
            out[0] = v
          }
        }
      }
    };
    return main
  }
}

theorem dynamicNc_rejected :
    dynamicNcOnPeerWrite.accepted = false ∧
    dynamicNcOnPeerWrite.noncoherentLoadsAccepted = false ∧
    dynamicNcOnPeerWrite.noncoherentViolations =
      [⟨`main, some `data, false, false, .peerWrittenBuffer `T.st⟩] := by
  decide +kernel

/-! ## 10. Positional args, `multimem_st`, `atomic_add`, and unresolved buffers -/

private def positionalNcAndDstPe : Program := tilescale {
  def positional_forms(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        rank = T.get_rank();
        if rank == 0: {
          T.st(data[0], 42, "gpu", "weak", False, 1)
        } else: {
          v = T.alloc_var("int32");
          T.ld(data[0], v, "gpu", "weak", False, True);
          out[0] = v
        }
      }
    };
    return main
  }
}

private def multimemStNc : Program := tilescale {
  def multimem_st_then_nc_load(): {
    @T.prim_func def main(
      src: T.Tensor((1,), "int32"),
      ring: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.multimem_st(src[0], ring[0]);
        v = T.alloc_var("int32");
        T.ld(ring[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

private def peerAtomicAddNc : Program := tilescale {
  def atomic_add_then_nc_load(): {
    @T.prim_func def main(
      data: T.Tensor((1,), "int32"),
      out: T.Tensor((1,), "int32")
    ): {
      with T.Kernel(1, threads=32) as bx: {
        T.atomic_add(data[0], 1, dst_pe=1);
        v = T.alloc_var("int32");
        T.ld(data[0], v, nc=True);
        out[0] = v
      }
    };
    return main
  }
}

private def unresolvedLoadBufferProg : Program :=
  ⟨.tileScale, [], none, .factory ⟨`f, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.ld [.pos (.binary .add (.integer 1) (.integer 2)),
                      .pos (.ident `v), .keyword `nc (.boolean true)]]]⟩ `main⟩

private def unresolvedPeerWriteProg : Program :=
  ⟨.tileScale, [], none, .factory ⟨`f, [], []⟩ []
    ⟨`main, [], [.kernel [.pos (.integer 1)] [`bx]
      [.invoke `T.st [.pos (.binary .add (.integer 1) (.integer 2)),
                      .pos (.integer 42), .keyword `dst_pe (.integer 1)],
       .invoke `T.ld [.pos (.index `readonly [.atIndex (.integer 0)]),
                      .pos (.ident `v), .keyword `nc (.boolean true)]]]⟩ `main⟩

theorem extraControls_rejected :
    positionalNcAndDstPe.accepted = false ∧
    positionalNcAndDstPe.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.st⟩] ∧
    multimemStNc.accepted = false ∧
    multimemStNc.noncoherentViolations =
      [⟨`main, some `ring, true, false, .peerWrittenBuffer `T.multimem_st⟩] ∧
    peerAtomicAddNc.accepted = false ∧
    peerAtomicAddNc.noncoherentViolations =
      [⟨`main, some `data, true, false, .peerWrittenBuffer `T.atomic_add⟩] ∧
    unresolvedLoadBufferProg.noncoherentLoadsAccepted = false ∧
    unresolvedLoadBufferProg.noncoherentViolations =
      [⟨`main, none, true, false, .unresolvedLoadBuffer⟩] ∧
    unresolvedPeerWriteProg.noncoherentLoadsAccepted = false ∧
    unresolvedPeerWriteProg.noncoherentViolations =
      [⟨`main, some `readonly, true, false, .unresolvedPeerWrite `T.st⟩] := by
  decide +kernel

/-- Base `.tileLang` mode is unaffected by the E-TS5 check. -/
theorem tileLang_unaffected (p : Program) (h : p.mode = .tileLang) :
    p.noncoherentLoadsAccepted = true ∧ p.noncoherentViolations = [] :=
  ⟨noncoherentLoadsAccepted_tileLang p h,
   (noncoherentLoadsAccepted_iff_nil p).mp (noncoherentLoadsAccepted_tileLang p h)⟩

/-! ## Axiom and trust-assumption audits -/

#axiomsClean noncoherentLoadsAccepted_tileLang
#axiomsClean noncoherentLoadsAccepted_iff_nil
#axiomsClean checkNoncoherentLoads_isOk_iff
#axiomsClean accepted_implies_noncoherentLoadsAccepted
#axiomsClean a07Baseline_accepted
#axiomsClean a07NoncoherentMutant_rejected
#axiomsClean a09_rejected_and_control_accepted
#axiomsClean positiveReadonlyNc_accepted
#axiomsClean reverseNcFalse_accepted
#axiomsClean reverseLocalWrite_accepted
#axiomsClean remoteReadLocalWrite_rejected
#axiomsClean putPeerAndLocal_checked
#axiomsClean dynamicNc_rejected
#axiomsClean extraControls_rejected
#axiomsClean tileLang_unaffected

#print_trust_assumptions noncoherentLoadsAccepted_tileLang
#print_trust_assumptions noncoherentLoadsAccepted_iff_nil
#print_trust_assumptions checkNoncoherentLoads_isOk_iff
#print_trust_assumptions accepted_implies_noncoherentLoadsAccepted

end VeriTile.Tests.TileScaleNoncoherentCheck
