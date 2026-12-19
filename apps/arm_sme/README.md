<!--
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
-->

# Arm SME and SME2 on the TVM LLVM CPU target

TVM's Relax legalization and its TIRx submodule work together. Apply both
changes to matching source trees. The examples use the public `tvm.compile`
entry point, and all machine instructions come from LLVM intrinsics.

## Running on an Apple Silicon SME host

From the TVM repository root, use a checkout with its recursive submodules,
Xcode command line tools, CMake, Ninja, and an LLVM distribution with AArch64.
This build was tested with Python 3.13, LLVM 22.1.5 and Apple Clang on an M4 Max.
Set `LLVM_BIN` to the directory containing your LLVM distribution's
`llvm-config`. Keep the Apple compiler as the CMake host compiler on Darwin.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install 'apache-tvm-ffi>=0.1.16' 'apache-tvm-ffi-orcjit>=0.1.3' \
    numpy ml_dtypes scipy pytest pytest-mock pytest-timeout pytest-benchmark \
    pytest-xdist psutil cloudpickle
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTVM_TIRX_USE_LLVM="$LLVM_BIN/llvm-config" \
    -DTVM_TIRX_USE_RUST=OFF -DTVM_TIRX_USE_CUDA=OFF \
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-lto_library,$LLVM_BIN/../lib/libLTO.dylib"
cmake --build build --parallel
```

The linker flag selects a matching LTO reader for LLVM archives containing
bitcode. Omit it if the LLVM package uses ordinary native objects. The Darwin
build extracts the SME lazy-save routines from the compiler's own compiler-rt.
ORC loads that object for kernels with private ZA because the relevant symbols
are private on macOS. Use a recent Apple toolchain with SME ABI support.

In each new shell with the virtual environment active, run the following from
the TVM root. Run the two test suites separately to use their own pytest settings.

```sh
export PYTHONPATH="$PWD/python:$PWD/3rdparty/tvm-tirx/python"
export TVM_LIBRARY_PATH="$PWD/build/lib"
export TVM_TIRX_LIBRARY_PATH="$PWD/build/lib"
python apps/arm_sme/kernels.py
python -m pytest tests/python/relax/test_arm_sme.py -q
(cd 3rdparty/tvm-tirx && python -m pytest tests/python/codegen/llvm/test_arm_sme.py -q)
```

## Selecting a target

```python
import tvm
import tvm_tirx as tx
from tvm_tirx.codegen import llvm
from tvm_tirx.script import tirx as T

host = tx.target.Target({
    "kind": "llvm",
    "mtriple": llvm.get_system_triple(),
    "mcpu": llvm.get_system_cpu(),
})
if not host.features.has_sme:
    raise RuntimeError("This example needs native SME support")


@T.function
def product(A: T.Tensor((67, 33), "float32"),
            B: T.Tensor((33, 29), "float32"),
            C: T.Tensor((67, 29), "float32")):
    T.func_attr(T.sme.attributes())
    T.evaluate(T.sme.gemm(C, A, B))


mod = tvm.compile(product, target=host).mod
assert "fmopa" in mod.inspect_source("asm")
```

For cross-compilation, set `mtriple` to the deployment triple and `mattr` to
`["+sme"]` or `["+sme2"]`. Only execute the output on compatible hardware and
an OS with the SME ABI. LLVM 19 or later is required for the new GEMM path.

## How lowering works

1. Relax `LegalizeOps` consults the effective target for each `relax.matmul`.
   Supported positive static rank-two products become an opaque private TIRx
   function. Batched, dynamic, zero-sized and unsupported type combinations
   keep the existing generic legalization. The normal TVM build and VM APIs work.
2. `T.sme.gemm` registers a serial LLVM tile instruction. `TileDispatch`
   validates matrix regions and lowers them to bounded panels. Each panel uses
   up to 128 elements per dimension, with at most 128 KiB of packed operands.
   K-major FP32 operands can be read directly. Streaming vector length determines
   the inner tile dimensions. Predicates cover M and N tails and narrow operands
   are zero-padded for a partial K group.
3. The LLVM AArch64 backend puts streaming mode, private ZA and optional ZT0
   attributes on the compute function. LLVM emits streaming transitions and
   manages the architectural calling convention. The packed entry point keeps
   the standard TVM ABI.

| Input types | Accumulator and output | Minimum ISA |
| --- | --- | --- |
| FP32 or FP16, matching | FP32 | SME |
| INT8 or UINT8, including mixed signs | INT32 | SME |
| INT16 or UINT16, matching | INT32 | SME2 |

Use row-major, non-overlapping input and output regions. `transpose_A` and
`transpose_B` are compile-time flags. Integer `alpha=1` and `beta=0` overwrite
the destination, while `beta=1` adds the previous destination. The current
implementation runs on one CPU thread. BF16, arbitrary scaling, automatic
layout tuning and instruction selection for general reductions remain open.

## Writing a custom kernel

Use `T.sme.lanes`, `predicate`, `load` and `store` for streaming vectors.
`zero`, `load_slice`, `store_slice`, `read_slice`, `write_slice` and `mopa`
access the shared ZA array. A tile number denotes a view of that array.
For example, clearing ZA0.S uses the mask 0x11 for ZA0.D and ZA4.D.
SME2 adds `fmla` and `dot` for groups of two or four vectors. Wrap effectful
instructions in `T.evaluate`. The caller owns bounds, predicates and ZA liveness.

For FP32 groups, `load4` and `get4` load and unpack four streaming vectors.
`slide(a, b, d)` forms a vector starting at lane `d` of the concatenation
of two vectors. Use a constant offset smaller than the active vector length.
`read4`, `read4_vertical` and `write4` access four consecutive ZA32 slices
starting on a multiple of four. `store4` and `store4_nt` write four contiguous
vectors with ordinary and non-temporal stores. Full groups require storage
for four full vectors. `prefetch(ptr, pg, level=2)` emits a predicated KEEP
hint for the selected cache level.

For lookup, request `T.sme.attributes(zt0=True)`. `load_zt` and `store_zt` each
access exactly 64 contiguous bytes. `lookup` decodes 2-bit or 4-bit packed
indices. The projection in [kernels.py](kernels.py) uses 16 FP32 table entries,
the low nibble first, and accumulates decoded weights directly into ZA.

The stencil example produces the interior of a halo-padded input for box and
star filters of radii 1 through 5. A shifted column of filter coefficients
and an input row form the two operands of each outer product. The reference
uses asymmetric random coefficients and an independent NumPy sliding window.
These are correctness examples. They do not establish performance parity
with a hand-tuned stencil microkernel.

## Scheduling ZAStencil with TVM

[The scheduled version](zastencil.py) starts from one scalar S-TIR stencil.
It covers FP32 stars and boxes of radii 1 through 5 on square interiors
whose side is a positive multiple of 256. The SME2 kernels require a 512-bit
streaming vector length. A runtime assertion checks it before tile access.
Use the earlier scalable example for other vector lengths and ragged shapes.

From this directory with the TVM environment above, run the following example.

```python
import numpy as np
import tvm_tirx as tx
from zastencil import build, pack, schedule, shapes

kind, r, n = "box", 3, 512
print(schedule(kind, r, n).trace)
src, _, dst = shapes(kind, r, n)
rng = np.random.default_rng(42)
a = tx.runtime.tensor(rng.standard_normal(src, dtype=np.float32))
weights = tx.runtime.tensor(pack(kind, r, rng.standard_normal((7, 7))))
out = tx.runtime.tensor(np.zeros(dst, dtype=np.float32))
module = build(kind, r, n)
module["main"](a, weights, out)
print(out.numpy()[0, :4])
```

### What the schedule does

The scalar expression sums all nonzero stencil terms at one output cell.
Radius specialization expands the sum at construction time. The two spatial
loops are the only loops in the initial S-TIR program. Both schedules split
them into outer tile coordinates and inner coordinates, then reorder the loops.

```python
yo, yi = sch.split(y, factors=[None, h])
xo, xi = sch.split(x, factors=[None, b])
sch.reorder(yo, xo, yi, xi)
sch.tensorize(yi, intrinsic_name)
```

- `column_first=True` interchanges `yo` and `xo`, so the kernel traverses
  tiles down a column. The default traverses them across a row.
- `sme=False` replaces tensorization with an additional split of the inner
  column loop and `sch.vectorize` over four FP32 lanes. This is a TVM CPU
  comparison using the same scalar expression, tile shape and coefficient
  storage. It is one explicit vector schedule, with no exhaustive CPU tuning.
- `sch.tensorize` matches the inner tile against a registered
  `s_tir.TensorIntrin` description with halo reads and a strided output.
  The implementation supplies the input-row reuse, ZA allocation, arithmetic,
  and stores. General tiling and loop interchange alone cannot derive these
  SME operations or the sliding accumulation algorithm.
- `build` attaches the streaming and private ZA attributes to the resulting
  function, inserts the vector length assertion and calls `tvm.compile`.
  The C source in this directory is used only to benchmark the original
  implementation. TVM emits the kernel through LLVM.

| Stencil | Interior side | Tile height × width | Tensor intrinsic |
| --- | --- | --- | --- |
| Star, radii 1–5 | All | 4 × 256 | SME2 grouped FMLA with input-row reuse and non-temporal group stores |
| Box, radius 1 | All | 4 × 256 | Same grouped FMLA algorithm |
| Box, radii 2–3 | Up to 1024 | 64 × 64 | FMOPA with two alternating eight-row halves of ZA |
| Other boxes | All remaining cases | 16 × 64 | FMOPA with four ZA32 tiles and streaming stores from 2048 |

One FP32 vector holds 16 values. Four vectors in a group represent 64
columns. In the ring algorithm one half of each tile retains partial sums
while the completed half is stored and cleared. Dense boxes update the
four tiles with the same coefficient vector and four adjacent input vectors.
The original C implementation also uses a transpose path for some wide stars
and switches large radius-2 boxes to direct MLA. This TVM implementation
uses the simpler fixed choices above, so some comparisons include a change
of algorithm.

Always use `pack` when coefficients change. Stars take the nonzero coefficients
in row-major order, with the center counted once. Boxes take a row-major
square. For FMOPA, a coefficient column is reversed and surrounded by zeros.
The zero padding is required by the intrinsic. `shapes` gives the exact
storage shapes. Both inputs have a radius-wide halo. Stars use a padded row
stride and preserve the halo and trailing padding of the destination. Boxes
write a compact interior. Use separate contiguous buffers and finite inputs.

### Selecting a tensorized implementation

The default `variant="sme"` uses the M4 Max policy in [zastencil.py](zastencil.py).
Use `variant="baseline"` in `schedule` or `build` for the original tile
implementation. The scalar program, tile shapes and loop ordering stay fixed.
The [paired measurements and experiments](zastencil_tuning.md) explain which
instructions changed and how to reproduce the comparison.

### Reproducing the measurements

From the TVM repository root with the sibling ZAStencil project available,
run the tests and comparison below. Use `--reference PATH` for another location.

```sh
python -m pytest -q apps/arm_sme/test_zastencil.py
python apps/arm_sme/benchmark_zastencil.py \
  --sizes 256 512 1024 2048 4096 8192 --repeats 5 --window 0.06 \
  --column --samples samples.csv > medians.csv
```

The benchmark links each TVM object separately and calls the TVM packed
entry point through its public FFI ABI. A separate library includes an
unmodified ZAStencil source file per stencil and calls its `w_zastencil`.
Both use the same input and output allocations and one native timing loop.
The benchmark checks every output against the original before timing.
The test suite also checks independent NumPy sliding-window sums, including
nonzero sentinels in unwritten cells. The command above measures the current default. The [original M4 Max
report](zastencil_results.md) predates the new primitives.
