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
"""Matched single-thread benchmark for S-TIR and native ZAStencil on macOS."""

import argparse
import csv
import ctypes as ct
import statistics
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tvm_ffi
from zastencil import VARIANTS, build, pack, shapes, target

HERE = Path(__file__).resolve().parent
FFI = Path(tvm_ffi.__file__).resolve().parent
CLANG = "/usr/bin/clang"


def reference(tmp, path, kind, r):
    source = path.resolve() / "src" / f"{kind}2d_r{r}_fp32.c"
    out = tmp / f"{kind}{r}.dylib"
    flags = ["-DSTAR"] if kind == "star" else []
    subprocess.run(
        [
            CLANG,
            "-O3",
            "-march=native+sme2",
            "-dynamiclib",
            *flags,
            f'-DZAS_PROGRAM="{source}"',
            "-I",
            str(FFI / "include"),
            str(HERE / "compare_zastencil.c"),
            "-o",
            str(out),
        ],
        check=True,
    )
    lib = ct.CDLL(str(out))
    lib.streaming_lanes.restype = ct.c_int
    if lib.streaming_lanes() != 16:
        raise RuntimeError("This comparison requires a streaming vector length of 512 bits")
    lib.prepare.argtypes = [ct.c_void_p]
    lib.prepare.restype = None
    lib.measure.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_double]
    lib.measure.restype = ct.c_double
    return lib


def compile_kernel(tmp, kind, r, n, variant):
    module = build(
        kind,
        r,
        n,
        sme=variant != "cpu",
        column_first=variant == "column",
        variant="sme" if variant == "column" else variant,
    )
    assembly = module.inspect_source("asm")
    if variant == "cpu":
        assert "smstart" not in assembly
    else:
        assert "smstart" in assembly and "smstop" in assembly
        assert ("fmopa" in assembly) or ("fmla" in assembly and "vgx4" in assembly)
    name = f"{kind}{r}_{n}_{variant}"
    obj = tmp / f"{name}.o"
    dylib = tmp / f"{name}.dylib"
    module.write_to_file(str(obj))
    # Use the exact emitted object. The linker supplies compiler-rt and the TVM FFI ABI.
    subprocess.run(
        [
            CLANG,
            "-dynamiclib",
            str(obj),
            str(FFI / "lib/libtvm_ffi.dylib"),
            f"-Wl,-rpath,{FFI / 'lib'}",
            "-o",
            str(dylib),
        ],
        check=True,
    )
    return ct.CDLL(str(dylib)).__tvm_ffi_main


def aligned(shape):
    """Allocate compact 64-byte aligned FP32 storage for the TVM packed ABI."""
    count = int(np.prod(shape))
    storage = np.empty(count + 16, dtype="float32")
    start = (-storage.ctypes.data % 64) // 4
    return storage[start : start + count].reshape(shape)


def compare(tmp, lib, kind, r, n, repeats, window, variants, record):
    src, weights, dst = shapes(kind, r, n)
    count = 4 * r + 1 if kind == "star" else (2 * r + 1) ** 2
    rng = np.random.default_rng(42 + r)
    raw = rng.standard_normal(count, dtype=np.float32)
    packed = aligned(weights)
    packed[:] = pack(kind, r, raw)
    # Reserve extra readable space for the original implementation's last load.
    a = aligned((src[0] + 8, src[1]))
    rng.random(a.shape, dtype=np.float32, out=a)
    out = aligned(dst)
    out.fill(0)
    calls = {"native": None}
    for name in variants:
        calls[name] = compile_kernel(tmp, kind, r, n, name)
    lib.prepare(raw.ctypes.data)

    def run(name, period):
        w = raw if name == "native" else packed
        elapsed = lib.measure(
            calls[name], a.ctypes.data, w.ctypes.data, out.ctypes.data, n, src[1], *weights, period
        )
        if elapsed < 0:
            raise RuntimeError(f"TVM call failed for {name} {kind} {r} {n}")
        return elapsed

    run("native", 0)
    expected = out.copy()
    for name in variants:
        out.fill(0)
        run(name, 0)
        for start in range(0, len(out), 128):
            section = slice(start, start + 128)
            np.testing.assert_allclose(
                out[section], expected[section], atol=5e-5, rtol=1e-5, equal_nan=False
            )
    del expected
    samples = {name: [] for name in calls}
    order = list(calls)
    for name in order:
        run(name, min(window, 0.03))
    for i in range(repeats):
        shift = i % len(order)
        for name in order[shift:] + order[:shift]:
            samples[name].append(run(name, window))
    if record is not None:
        for i in range(repeats):
            record.writerow([kind, r, n, i + 1, *[f"{samples[name][i]:.6f}" for name in order]])
    medians = {name: statistics.median(times) for name, times in samples.items()}
    return [
        kind,
        r,
        n,
        *[f"{t:.3f}" for t in medians.values()],
        f"{2 * count * n * n / medians['sme'] / 1e3:.3f}",
        f"{medians['native'] / medians['sme']:.5f}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE.parents[2] / "ZAStencil")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--radii", type=int, nargs="+", default=range(1, 6))
    parser.add_argument("--kinds", nargs="+", choices=["star", "box"], default=["star", "box"])
    parser.add_argument("--window", type=float, default=0.1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--column", action="store_true", help="Also test the interchanged outer loops"
    )
    parser.add_argument("--samples", type=Path, help="Write individual timing windows as CSV")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[*VARIANTS, "cpu", "column"],
    )
    args = parser.parse_args()
    if sys.platform != "darwin" or not target().features.has_sme2:
        raise SystemExit("Use a macOS host with SME2")
    if args.window <= 0 or args.repeats < 1:
        parser.error("Positive window and repeats required")
    variants = ["cpu", "sme"] + (["column"] if args.column else [])
    if args.variants:
        if args.column:
            parser.error("Select column in --variants or use --column with the defaults")
        variants = args.variants
        if len(set(variants)) != len(variants) or "sme" not in variants:
            parser.error("Include sme exactly once and avoid duplicate kernels")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "kind",
            "r",
            "n",
            "native_us",
            *[v + "_us" for v in variants],
            "sme_gflops",
            "sme_over_native",
        ]
    )
    output = args.samples.open("w", encoding="utf-8", newline="") if args.samples else nullcontext()
    with tempfile.TemporaryDirectory() as root, output as stream:
        record = csv.writer(stream, lineterminator="\n") if stream else None
        if record is not None:
            record.writerow(
                ["kind", "r", "n", "repeat", "native_us", *[v + "_us" for v in variants]]
            )
        tmp = Path(root)
        for kind in args.kinds:
            for r in args.radii:
                lib = reference(tmp, args.reference, kind, r)
                for n in args.sizes:
                    writer.writerow(
                        compare(tmp, lib, kind, r, n, args.repeats, args.window, variants, record)
                    )
                    if stream:
                        stream.flush()
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
