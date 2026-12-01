"""Run the shared correspondence gate on both T01 files and their reviewed launch ABI."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.check_body_corpus import jit_functions
from scripts.bench.jit_correspondence import check


def main():
    kernel = "producer_consumer_kernel"
    abi = {
        "pointers": [["input_ptr", "fp32"], ["output_ptr", "fp32"],
                     ["queue_ptr", "fp32"], ["signal_ptr", "i64"]],
        "scalars": [["num_inputs", "integer"]],
        "constexpr": ["rank", "num_ranks", "queue_size", "BLOCK_SIZE",
                      "NUM_PRODUCER_SMS", "NUM_CONSUMER_SMS"],
    }
    lean = (HERE / "Kernels.lean").read_text()
    sources = (
        ("", kernel, "e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913"),
        ("-fixed", kernel + "_fixed", "70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2"),
    )
    for suffix, definition, expected_digest in sources:
        path = HERE / f"01-distributed-notify-wait{suffix}.py"
        if sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"{path.name}: source SHA-256 differs from the pinned file")
        if [x["function"] for x in jit_functions(path)] != [kernel]:
            raise ValueError(f"{path.name}: expected one distributed JIT named {kernel}")
        result = check(path.read_text(), lean, kernel, definition, "callSignature", abi)
        if (result["status"], result["mode"], result["statements"]) != ("PASS", "pasted_body", 2):
            raise ValueError(f"{path.name}: incomplete correspondence: {result}")
        print(f"{path.name}: PASS ({definition}, complete body and launch ABI)")


if __name__ == "__main__":
    main()
