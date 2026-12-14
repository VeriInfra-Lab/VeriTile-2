"""Check the pin, the original pointer projection, and the single inline-view rewrite."""
import ast
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
PIN_SHA256 = "708953b97216d50fbbe3f097de80b2e34198708b42d2a1c1b4ccefa9edc81d53"


def body(code, marker):
    fragment = code.split(marker, 1)[1].split("triton {", 1)[1].split("}", 1)[0]
    return ast.parse(textwrap.dedent(fragment)).body


def same(left, right):
    return [ast.dump(stmt) for stmt in left] == [ast.dump(stmt) for stmt in right]


def check(source, adapter, kernel):
    if sha256(source.encode()).hexdigest() != PIN_SHA256:
        raise ValueError("p2p.py:65–85 differs from the pinned function")
    original = ast.parse(source).body[0].body
    if not same(body(adapter, "with_pointer_views binding"), [original[0], original[-1]]):
        raise ValueError("the pointer adapter diverged from the two address statements")

    expected = deepcopy(original[1:])
    view = original[0].value
    operands = expected[-1].value.args
    for operand in operands[:2]:
        operand.left = ast.Call(ast.Attribute(ast.Name("tl", ast.Load()), "cast", ast.Load()),
                                [view.func.value, *view.args], [])
    if not same(body(kernel, "with_triton_signature signature"), expected):
        raise ValueError("the typed Body differs beyond the two inline casts")


def main():
    source = (HERE / "p2p.py.txt").read_text().split("@triton_dist.jit", 1)[1]
    source = "@triton_dist.jit" + source
    adapter = (HERE / "Partition.lean").read_text()
    kernel = (HERE / "Kernels.lean").read_text()
    check(source, adapter, kernel)
    for change in [
        (source.replace("tl.cdiv", "min"), adapter, kernel),
        (source, adapter.replace("tl.int8", "tl.int32"), kernel),
        (source, adapter, kernel.replace("tl.int8", "tl.int32", 1)),
        (source, adapter, kernel.replace("data_copy_begin,", "data_copy_end,", 1)),
        (source, adapter, kernel.replace("pid *", "pid +")),
        (source, adapter, kernel.replace("getmem_block", "getmem_nbi_block")),
    ]:
        try:
            check(*change)
        except ValueError:
            continue
        raise AssertionError("a changed source, address, partition, or completion went undetected")
    print("Root 55 verified against the pinned function and both projections. 6 mutations rejected.")


if __name__ == "__main__":
    main()
