# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Schedule checks and independent numeric validation of the FP32 stencils."""

import numpy as np
import pytest
from zastencil import build, pack, schedule, shapes, target

import tvm
import tvm_tirx as tx
from tvm_tirx.codegen import llvm
from tvm_tirx.script import tirx as T


def test_invalid_sizes_and_weights():
    with pytest.raises(ValueError, match="multiple"):
        shapes("box", 2, 257)
    with pytest.raises(ValueError, match="radius"):
        shapes("star", 6, 256)
    with pytest.raises(ValueError, match="coefficient"):
        pack("star", 2, [1, 2])


def test_vector_schedule():
    trace = str(schedule("star", 1, 512, sme=False).trace)
    assert trace.count(".split(") == 3 and ".reorder(" in trace
    assert ".vectorize(" in trace and ".tensorize(" not in trace


@pytest.mark.parametrize(
    "kind,r,n,tile",
    [
        ("star", 2, 512, "4x256"),
        ("box", 1, 256, "4x256"),
        ("box", 2, 512, "64x64"),
        ("box", 3, 2048, "16x64"),
        ("box", 5, 1024, "16x64"),
    ],
)
def test_tensor_schedule(kind, r, n, tile):
    if (llvm.version_major(allow_none=True) or 0) < 19 or not llvm.backend_enabled(
        "aarch64-linux-gnu"
    ):
        pytest.skip("Requires LLVM with AArch64")
    sch = schedule(kind, r, n)
    trace = str(sch.trace)
    assert trace.count(".split(") == 2 and ".reorder(" in trace
    assert ".tensorize(" in trace and f"{tile}_fp32" in trace
    assert str(schedule(kind, r, n, column_first=True).trace) != trace


@pytest.fixture(scope="module")
def native_sme2():
    if (llvm.version_major(allow_none=True) or 0) < 19 or not target().features.has_sme2:
        pytest.skip("Requires a native SME2 CPU and LLVM 19+")

    @T.function
    def lanes(out: T.Tensor((1,), "int32")):
        T.func_attr(T.sme.attributes())
        out[0] = T.sme.lanes()

    result = tx.runtime.empty((1,), "int32")
    tvm.compile(lanes, target=target()).mod["lanes"](result)
    if result.numpy()[0] != 16:
        pytest.skip("Requires a 512-bit streaming vector length")


@pytest.mark.parametrize("kind", ["star", "box"])
@pytest.mark.parametrize("r", range(1, 6))
def test_native_stencil(kind, r, native_sme2):
    n = 256
    src, _, dst = shapes(kind, r, n)
    rng = np.random.default_rng(2026 + r)
    a = rng.standard_normal(src, dtype=np.float32)
    w = 2 * r + 1
    matrix = rng.standard_normal((w, w), dtype=np.float32)
    mask = np.ones((w, w), dtype=bool)
    if kind == "star":
        i, j = np.indices((w, w))
        mask = (i == r) | (j == r)
    raw = matrix[mask]
    matrix[~mask] = 0
    # Include padding and halo in the comparison and make spurious writes visible.
    ref = np.full(dst, -13, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(a, (w, w))
    start = r if kind == "star" else 0
    ref[start : start + n, start : start + n] = np.einsum(
        "ijkl,kl->ij", windows[:n, :n], matrix, dtype=np.float64
    )
    module = build(kind, r, n)
    asm = module.inspect_source("asm")
    assert "smstart" in asm and "smstop" in asm
    assert ("vgx4" if kind == "star" or r == 1 else "fmopa") in asm
    c = tx.runtime.tensor(np.full(dst, -13, dtype=np.float32))
    module["main"](tx.runtime.tensor(a), tx.runtime.tensor(pack(kind, r, raw)), c)
    np.testing.assert_allclose(c.numpy(), ref, rtol=1e-5, atol=5e-5)


@pytest.mark.parametrize("kind,r", [("star", 3), ("box", 2), ("box", 5)])
def test_streaming_boundary(kind, r, native_sme2):
    """The rightmost tap must use the tail, including on the final row and tile."""
    n = 2048
    src, _, dst = shapes(kind, r, n)
    a = np.arange(np.prod(src), dtype=np.float32).reshape(src)
    ref = np.full(dst, -13, dtype=np.float32)
    if kind == "star":
        taps = np.zeros(4 * r + 1, dtype=np.float32)
        taps[3 * r] = 1
        ref[r : r + n, r : r + n] = a[r : r + n, 2 * r : 2 * r + n]
    else:
        taps = np.zeros((2 * r + 1) ** 2, dtype=np.float32)
        taps[-1] = 1
        ref[:] = a[2 * r :, 2 * r :]
    module = build(kind, r, n)
    asm = module.inspect_source("asm")
    assert "pldl2keep" in asm and "ext\t" in asm
    assert any("stnt1w" in line and "pn" in line for line in asm.splitlines())
    out = tx.runtime.tensor(np.full(dst, -13, dtype=np.float32))
    module["main"](tx.runtime.tensor(a), tx.runtime.tensor(pack(kind, r, taps)), out)
    np.testing.assert_array_equal(out.numpy(), ref)


def test_ablation_schedule(native_sme2):
    """Keep schedule structure fixed and vary only the inner implementation."""
    traces = []
    for variant in ("baseline", "shift", "store", "local_l2", "ahead_l1", "prefetch", "sme"):
        sch = schedule("box", 3, 4096, variant=variant)
        traces.append(str(sch.trace).split("zastencil_box_r3_16x64_fp32")[0])
    assert ".tensorize(" in traces[0] and len(set(traces)) == 1
    with pytest.raises(ValueError, match="variant"):
        schedule("box", 3, 4096, variant="invalid")
