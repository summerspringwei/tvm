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
"""Native SME stencil and SME2 weight-only lookup projection examples."""

import numpy as np

import tvm
import tvm_tirx as tx
from tvm_tirx.codegen import llvm
from tvm_tirx.script import tirx as T


def projection(m, n, k):
    """Multiply X.T by weights encoded as two low-nibble-first indices per byte."""
    if min(m, n, k) <= 0 or n % 2:
        raise ValueError("Expected positive dimensions and even output width")

    @T.function
    def project(
        X: T.Tensor((k, m), "float32"),
        W: T.Tensor((k, n // 2), "uint8"),
        Table: T.Tensor((16,), "float32"),
        Y: T.Tensor((m, n), "float32"),
    ):
        T.func_attr(T.sme.attributes(zt0=True))
        T.evaluate(T.sme.load_zt(Table.ptr_to([0])))
        size = T.sme.lanes()
        for by, bx in T.grid(T.ceildiv(m, size), T.ceildiv(n, size)):
            row = by * size
            col = bx * size
            pm = T.sme.predicate(m - row)
            pn = T.sme.predicate(n - col)
            pi = T.sme.predicate(T.min(size, n - col) // 2, "uint8")
            T.evaluate(T.sme.zero(0x11))
            for z in T.serial(k):
                a = T.sme.load(X.ptr_to([z, row]), pm)
                codes = T.sme.load(W.ptr_to([z, col // 2]), pi, "uint8")
                b = T.sme.lookup(codes)
                T.evaluate(T.sme.mopa(0, pm, pn, a, b))
            for i in T.serial(T.min(size, m - row)):
                T.evaluate(T.sme.store_slice(0, i, pn, Y.ptr_to([row + i, col])))

    return project


# Architectural maximum streaming vector length is 2048 bits.
_MAX_LANES = 2048 // 32


def pack_stencil(weights):
    """Shift coefficient columns so a single vector load supplies all output rows."""
    w = weights.shape[0]
    if weights.shape != (w, w) or w % 2 != 1:
        raise ValueError("Expected an odd square filter")
    base = _MAX_LANES + w - 2
    packed = np.zeros((w, base + _MAX_LANES), dtype="float32")
    for p in range(w):
        packed[:, base - p] = weights[p, :]
    return packed


def stencil(n, radius):
    """Produce the n by n interior from a halo-padded square input."""
    w = 2 * radius + 1
    base = _MAX_LANES + w - 2
    padded = n + 2 * radius

    @T.function
    def apply_stencil(
        A: T.Tensor((padded, padded), "float32"),
        P: T.Tensor((w, base + _MAX_LANES), "float32"),
        B: T.Tensor((n, n), "float32"),
    ):
        T.func_attr(T.sme.attributes())
        size = T.sme.lanes()
        for by, bx in T.grid(T.ceildiv(n, size), T.ceildiv(n, size)):
            row = by * size
            col = bx * size
            rows = T.min(size, n - row)
            pm = T.sme.predicate(rows)
            pn = T.sme.predicate(n - col)
            T.evaluate(T.sme.zero(0x11))
            for p, j in T.grid(rows + 2 * radius, w):
                weights = T.sme.load(P.ptr_to([j, base - p]), pm)
                values = T.sme.load(A.ptr_to([row + p, col + j]), pn)
                T.evaluate(T.sme.mopa(0, pm, pn, weights, values))
            for i in T.serial(rows):
                T.evaluate(T.sme.store_slice(0, i, pn, B.ptr_to([row + i, col])))

    return apply_stencil


def check_projection(target, rng):
    m, n, k = 23, 30, 31
    mod = tvm.compile(projection(m, n, k), target=target).mod
    asm = mod.inspect_source("asm")
    assert "luti4" in asm and "fmopa" in asm
    x = rng.standard_normal((k, m), dtype=np.float32)
    table = rng.standard_normal(16, dtype=np.float32)
    ids = rng.integers(0, 16, (k, n), dtype=np.uint8)
    packed = ids[:, ::2] | (ids[:, 1::2] << 4)
    out = tx.runtime.empty((m, n), "float32")
    mod["project"](tx.runtime.tensor(x), tx.runtime.tensor(packed), tx.runtime.tensor(table), out)
    np.testing.assert_allclose(out.numpy(), x.T @ table[ids], atol=1e-5, rtol=1e-5)
    print("SME2 4-bit projection passed")


def check_stencils(target, rng):
    n = 37
    for r in range(1, 6):
        mod = tvm.compile(stencil(n, r), target=target).mod
        assert "fmopa" in mod.inspect_source("asm")
        src = rng.standard_normal((n + 2 * r, n + 2 * r), dtype=np.float32)
        out = tx.runtime.empty((n, n), "float32")
        w = 2 * r + 1
        windows = np.lib.stride_tricks.sliding_window_view(src, (w, w))
        weights = rng.standard_normal((w, w), dtype=np.float32)
        for pattern in ("box", "star"):
            if pattern == "star":
                i, j = np.indices((w, w))
                weights[(i != r) & (j != r)] = 0
            mod["apply_stencil"](
                tx.runtime.tensor(src), tx.runtime.tensor(pack_stencil(weights)), out
            )
            ref = np.einsum("ijkl,kl->ij", windows, weights, dtype=np.float64)
            np.testing.assert_allclose(out.numpy(), ref, atol=2e-5, rtol=1e-5)
            print(f"SME {pattern} radius {r} passed")


if __name__ == "__main__":
    host = tx.target.Target(
        {"kind": "llvm", "mtriple": llvm.get_system_triple(), "mcpu": llvm.get_system_cpu()}
    )
    if not host.features.has_sme:
        raise SystemExit("Expected an SME-capable native LLVM CPU")
    rng = np.random.default_rng(42)
    check_stencils(host, rng)
    if host.features.has_sme2:
        check_projection(host, rng)
