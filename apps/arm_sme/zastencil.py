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
"""S-TIR schedule and SME tensor intrinsics for 512-bit FP32 ZAStencil tiles."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import tvm
import tvm_tirx as tx
from tvm import s_tir
from tvm.s_tir import script as Ts
from tvm_tirx.codegen import llvm
from tvm_tirx.script import tirx as T


def target():
    return tx.target.Target(
        {"kind": "llvm", "mcpu": llvm.get_system_cpu(), "mtriple": llvm.get_system_triple()}
    )


def _validate(kind, r, n):
    if kind not in ("star", "box") or r not in range(1, 6):
        raise ValueError("Expected star or box, radius 1 through 5")
    if n <= 0 or n % 256:
        raise ValueError("The interior side must be a positive multiple of 256")


def _direct(kind, r):
    return kind == "star" or r == 1


def shapes(kind, r, n):
    """Return the source, coefficient and destination shapes, including halo storage."""
    _validate(kind, r, n)
    extent = n + 2 * r
    if kind == "star":
        source = (extent, (extent + 15) // 16 * 16)
        return source, (1, 4 * r + 1), source
    w = 2 * r + 1
    return (extent, extent), (w, w if _direct(kind, r) else 64), (n, n)


def pack(kind, r, weights):
    """Return the packed coefficient tensor required by both scheduled variants."""
    _, shape, _ = shapes(kind, r, 256)
    raw = np.asarray(weights, dtype="float32").reshape(-1)
    w = 2 * r + 1
    if raw.size != (4 * r + 1 if kind == "star" else w * w):
        raise ValueError("Incorrect coefficient count")
    if _direct(kind, r):
        return np.ascontiguousarray(raw.reshape(shape))
    # For input row p, output lane y reads the coefficient at base-p+y.
    result = np.zeros(shape, dtype="float32")
    result[:, 15 : 15 + w] = raw.reshape(w, w)[::-1].T
    return result


def _terms(kind, r):
    w = 2 * r + 1
    for i in range(w):
        for j in range(w):
            if kind == "star":
                if i == r:
                    yield i, j, 0, r + j
                elif j == r:
                    yield i, j, 0, i if i < r else 2 * r + i
            else:
                yield (
                    i,
                    j,
                    (i if _direct(kind, r) else j),
                    (j if _direct(kind, r) else 15 + 2 * r - i),
                )


def _point(a, w, y, x, terms):
    return sum(a[y + i, x + j] * w[u, v] for i, j, u, v in terms)


def scalar(kind, r, n):
    """A pure pointwise stencil. No SME operations or loop tiling appear here."""
    src, weights, dst = shapes(kind, r, n)
    rows, cols = weights
    offset = r if kind == "star" else 0
    w = 2 * r + 1
    terms = tuple(_terms(kind, r))

    @Ts.function
    def main(
        A: T.Tensor(src, "float32"), W: T.Tensor(weights, "float32"), C: T.Tensor(dst, "float32")
    ):
        T.func_attr({"tirx.noalias": True})
        for i, j in T.grid(n, n):
            with Ts.sblock("stencil"):
                y, x = Ts.axis.remap("SS", [i, j])
                Ts.reads(A[y : y + w, x : x + w], W[0:rows, 0:cols])
                Ts.writes(C[y + offset, x + offset])
                C[y + offset, x + offset] = _point(A, W, y, x, terms)

    return main


def _panel(shape):
    pitch = T.dynamic("pitch", "int32")
    offset = T.dynamic("offset", "int32")
    return T.Tensor(shape, "float32", layout=T.TileLayout(T.S[shape : [pitch, 1]] + offset))


def _load4(a, p, x):
    value = T.bind_(T.sme.load4(a.ptr_to([p, x])))
    return [T.bind_(T.sme.get4(value, q)) for q in range(4)]


@dataclass(frozen=True)
class Policy:
    """Compile-time choices for a tensorized tile, independent of loop order."""

    slide: bool = False
    grouped: bool = False
    input_height: int = 0
    prefetch_level: int = 1


VARIANTS = ("baseline", "shift", "store", "both", "local_l2", "ahead_l1", "prefetch", "sme")


def policy(kind, r, n, variant):
    """Select a fixed implementation before compilation. Other variants isolate one change."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown scheduling variant {variant}")
    slide = variant in ("sme", "shift", "both") and (kind == "star" or r > 1)
    grouped = variant in ("sme", "store", "both") and n >= 2048 and not _direct(kind, r)
    ahead = variant in ("sme", "prefetch", "ahead_l1") and n >= 2048
    # On M4 Max these stars already stream efficiently with lane reuse alone.
    if variant == "sme" and kind == "star" and r in (1, 5) and n >= 4096:
        ahead = False
    level = 2 if variant == "local_l2" or (ahead and variant != "ahead_l1") else 1
    return Policy(slide, grouped, n + 2 * r if ahead else 0, level)


def _windows(a, row, x, r):
    # The center group feeds the vertical taps as well as every right shift.
    center = _load4(a, row, x + r)
    yield r, center
    tail = T.bind_(T.sme.load(a.ptr_to([row, x + r + 64]), T.sme.predicate(r)))
    for d in range(1, r + 1):
        yield r - d, _load4(a, row, x + r - d)
        yield r + d, [T.sme.slide(v, nxt, d) for v, nxt in zip(center, [*center[1:], tail])]


def _store_tile(c, row):
    # Interleave the four column tiles into contiguous 64-element output rows.
    with T.serial(4) as q:
        tiles = [T.bind_(T.sme.read4(t, 4 * q)) for t in range(4)]
        for i in range(4):
            T.evaluate(
                T.sme.store4_nt(
                    c.ptr_to([row + 4 * q + i, 0]), *[T.sme.get4(tile, i) for tile in tiles]
                )
            )


def _prefetch(a, row, columns, pg, plan, tail=0):
    # The match tensor is a view of the entire input allocation. Check the
    # future row against the parent extent, not the last row of this tile.
    layout = s_tir.match_shape_stride_pattern(a.ty)
    future = row + 16
    valid = layout.elem_offset < (plan.input_height - future) * layout.strides[0]
    ahead = T.bind_(T.Select(valid, future, row))
    for col in columns:
        mask = T.sme.predicate(tail) if tail and col == columns[-1] else pg
        T.evaluate(T.sme.prefetch(a.ptr_to([ahead, col]), mask, level=plan.prefetch_level))


def _outer(a, weights, c, r, pg, ring, streaming, plan):
    # Four 16x16 tiles share a single left operand for each filter column.
    def update(row, p, rotate=False):
        if plan.input_height:
            _prefetch(a, row, (0, 32, 64), pg, plan, tail=2 * r)
        elif streaming:
            ahead = T.min(row + 10, 15 + 2 * r)
            for col in (0, 32, 64):
                T.evaluate(T.sme.prefetch(a.ptr_to([ahead, col]), pg, level=plan.prefetch_level))
        windows = _windows(a, row, 0, r) if plan.slide else ((j, None) for j in range(2 * r + 1))
        for j, values in windows:
            left = T.bind_(T.sme.load(weights.ptr_to([j, 15 + 2 * r - p]), pg))
            if rotate:
                left = T.bind_(T.sme.slide(left, left, 8))
            for t, right in enumerate(values or _load4(a, row, j)):
                T.evaluate(T.sme.mopa(t, pg, pg, left, right))

    def drain(row, offset, clear=True):
        if streaming and plan.grouped:
            _store_tile(c, row)
            return
        with T.serial(8 if ring else 16) as y:
            for t in range(4):
                ptr = c.ptr_to([row + y, 16 * t])
                if streaming:
                    value = T.sme.read_slice(t, y, pg, T.broadcast(0.0, T.sme.lanes()))
                    T.evaluate(
                        T.call_llvm_intrin("llvm.aarch64.sve.stnt1", value, pg, ptr, ty="void")
                    )
                else:
                    T.evaluate(T.sme.store_slice(t, y + offset, pg, ptr))
        if clear:
            z = T.broadcast(0.0, T.sme.lanes())
            for t in range(4):
                for i in (offset, offset + 4):
                    T.evaluate(T.sme.write4(t, i, z, z, z, z))

    if not ring:
        with T.serial(16 + 2 * r) as p:
            update(p, p)
        drain(0, 0, False)
        return
    # Keep half-finished output rows live across successive input bands.
    with T.serial(16) as p:
        update(p, p)
    drain(0, 0)
    with T.serial(3) as block:
        y = 16 + block * 16
        with T.serial(8) as p:
            update(y + p, p + 8, True)
        drain(y - 8, 8)
        with T.serial(8) as p:
            update(y + 8 + p, p + 8)
        drain(y, 0)
    with T.serial(2 * r) as p:
        update(64 + p, p + 8, True)
    drain(56, 8, False)


def _grouped(a, weights, c, kind, r, pg, plan):
    # Each ZA vector group holds 64 outputs. Reuse the same input row
    # across every output row in the tile that needs it.
    terms = tuple(_terms(kind, r))
    indexed = kind == "star" and r >= 4
    if indexed:
        groups = [
            T.bind_(
                T.call_llvm_intrin(
                    "llvm.aarch64.sve.ld1rq",
                    T.sme.predicate(min(4, len(terms) - i)),
                    weights.ptr_to([0, i]),
                    ty="float32xvscalex4",
                )
            )
            for i in range(0, len(terms), 4)
        ]
        coeff = {(i, j): v for i, j, u, v in terms}
    else:
        coeff = {(i, j): T.bind_(T.broadcast(weights[u, v], T.sme.lanes())) for i, j, u, v in terms}
    for p in range(4 + 2 * r):
        if plan.input_height:
            if kind == "star":
                if 0 <= p - r < 4:
                    col = r + (p - r) * 64
                    _prefetch(a, r, (col, col + 32), pg, plan)
            else:
                _prefetch(a, p, (0, 64, 128, 192), pg, plan)
        with T.serial(4) as group:
            if plan.slide and kind == "star" and r <= p < r + 4:
                windows = _windows(a, p, group * 64, r)
            else:
                windows = ((j, None) for j in range(2 * r + 1))
            for j, values in windows:
                rows = [y for y in range(4) if (p - y, j) in coeff]
                if not rows:
                    continue
                vectors = values or _load4(a, p, group * 64 + j)
                for y in rows:
                    value = coeff[p - y, j]
                    if indexed:
                        T.evaluate(
                            T.call_llvm_intrin(
                                "llvm.aarch64.sme.fmla.lane.vg1x4",
                                4 * y + group,
                                *vectors,
                                groups[value // 4],
                                value % 4,
                                ty="void",
                            )
                        )
                    else:
                        T.evaluate(T.sme.fmla(4 * y + group, vectors, value))
    with T.serial(4) as y:
        for t in range(4):
            T.evaluate(T.sme.store_group(y * 4 + t, c.ptr_to([y, 64 * t])))


@lru_cache
def _register(kind, r, h, b, streaming, plan):
    _, weights, _ = shapes(kind, r, 256)
    rows, cols = weights
    ah, aw = h + 2 * r, b + 2 * r
    w = 2 * r + 1
    terms = tuple(_terms(kind, r))

    @Ts.function
    def desc(
        A: T.Tensor((ah, aw), "float32"),
        W: T.Tensor(weights, "float32"),
        C: T.Tensor((h, b), "float32"),
    ):
        with Ts.sblock("root"):
            Ts.reads(A[0:ah, 0:aw], W[0:rows, 0:cols])
            Ts.writes(C[0:h, 0:b])
            for i, j in T.grid(h, b):
                with Ts.sblock("stencil"):
                    y, x = Ts.axis.remap("SS", [i, j])
                    Ts.reads(A[y : y + w, x : x + w], W[0:rows, 0:cols])
                    Ts.writes(C[y, x])
                    C[y, x] = _point(A, W, y, x, terms)

    def emit(a, weight, c):
        pg = T.bind_(T.sme.predicate(16))
        T.evaluate(T.sme.zero())
        if _direct(kind, r):
            _grouped(a, weight, c, kind, r, pg, plan)
        else:
            _outer(a, weight, c, r, pg, h == 64, streaming, plan)

    @Ts.function
    def impl(A: _panel((ah, aw)), W: T.Tensor(weights, "float32"), C: _panel((h, b))):
        with Ts.sblock("root"):
            Ts.reads(A[0:ah, 0:aw], W[0:rows, 0:cols])
            Ts.writes(C[0:h, 0:b])
            emit(A, W, C)

    name = f"zastencil_{kind}_r{r}_{h}x{b}_fp32" + ("_streaming" if streaming else "")
    if plan.slide:
        name += "_shift"
    if plan.grouped:
        name += "_store"
    if plan.input_height:
        name += f"_ahead_{plan.input_height}"
    if plan.prefetch_level != 1:
        name += f"_l{plan.prefetch_level}"
    s_tir.TensorIntrin.register(name, desc, impl)
    return name


def schedule(kind, r, n, *, sme=True, column_first=False, variant="sme"):
    """Split the spatial loops, interchange tile loops and tensorize the inner tile."""
    sch = s_tir.Schedule(scalar(kind, r, n))
    y, x = sch.get_loops(sch.get_sblock("stencil"))
    plan = policy(kind, r, n, variant) if sme else Policy()
    h, b = (4, 256) if _direct(kind, r) else (16, 64)
    if kind == "box" and r in (2, 3) and n <= 1024:
        h = 64
    yo, yi = sch.split(y, factors=[None, h])
    xo, xi = sch.split(x, factors=[None, b])
    outer = (xo, yo) if column_first else (yo, xo)
    sch.reorder(*outer, yi, xi)
    if sme:
        sch.tensorize(yi, _register(kind, r, h, b, n >= 2048 and not _direct(kind, r), plan))
    else:
        _, lanes = sch.split(xi, factors=[None, 4])
        sch.vectorize(lanes)
    return sch


def build(kind, r, n, *, sme=True, column_first=False, variant="sme"):
    sch = schedule(kind, r, n, sme=sme, column_first=column_first, variant=variant)
    f = sch.mod["main"]
    if sme:
        guard = tx.ir.AssertStmt(
            T.sme.lanes() == 16,
            tx.ir.StringImm("RuntimeError"),
            [tx.ir.StringImm("ZAStencil requires a 512-bit streaming vector length")],
        )
        f = f.with_body([guard, f.body])
        for attr, value in T.sme.attributes().items():
            f = f.with_attr(attr, value)
    return tvm.compile(f, target=target()).mod
