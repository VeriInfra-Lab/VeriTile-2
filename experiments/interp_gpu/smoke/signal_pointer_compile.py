"""Compile the pinned T03 and T07 put-with-signal kernels without launching them."""
from hashlib import sha256

from experiments.interp_gpu.internode_logical.harness import definitions, tutorial_file


TUTORIALS = {
    "T03": ("03-inter-node-allgather.py", "47541ed88b9e47eff3140b65b2ab1fb96b635b2f80a2c786d3fda26f941f9311"),
    "T07": ("07-overlapping-allgather-gemm.py", "34692d7a2fe28370aee901a63139545bb618168062d07a2a86c58d3abc5ede44"),
}


def run(inputs, outputs, launch):
    import torch

    site = launch["site"]
    signal = {"int32": torch.int32, "int64": torch.int64}[launch["signal"]]
    filename, expected = TUTORIALS[site]
    source = tutorial_file(filename)
    if sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{filename} differs from Triton-distributed 7908e4ea")
    tutorial = definitions(source)

    # warmup wraps each torch dtype as a pointer argument and compiles only.
    # The nonzero rank and multi-node grid retain the remote transfer path.
    if site == "T03":
        kernel = tutorial.all_gather_push_1d_kernel
        args = (torch.int8, 256, signal, 8, 3, 15)
    else:
        kernel = tutorial.nvshmem_device_producer_p2p_put_block_kernel
        args = (torch.float16, signal, 128, 2, 15, 3, 2, 8)
    print(f"compiling {filename} {site}: signal={signal}", flush=True)
    binary = kernel.warmup(*args, grid=(8,))
    if binary is None:
        raise RuntimeError("warmup returned no compiled kernel")
    print(f"compiled {site}: {binary.hash}", flush=True)
