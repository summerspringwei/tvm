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

# Original TVM ZAStencil on Apple M4 Max

This report records the original implementation, now available as
`variant="baseline"`. See the [paired comparison](zastencil_tuning.md) for
the current default and the effect of each optimization.

The TVM SME2 schedule reached **88.5% of native ZAStencil throughput**
and **7.04× the throughput of the vectorized TVM CPU schedule**
across 60 equally weighted cases. It matched or beat the original in
14 cases and reached at least 95% of it in 24.
All three TVM variants passed the native output check on every case.

The fastest relative case was the 2048² box of radius 1 at 1.75×
native. The slowest was the 8192² box of radius 3 at 0.60×.
The highest effective rate was 769.1 GFLOP/s on the
512² box of radius 5. Rates count two operations per nonzero stencil term per
output cell, excluding operations on padded zeros.

## What the schedule contributes

The same scalar S-TIR source supplies both TVM paths. Splitting, reordering
and vectorizing the spatial loops produces the CPU baseline. Registering
a tile descriptor and its SME implementation enables the schedule to replace
the inner loops through tensorization. This comparison measures the entire
change, including the microkernel and memory operations. It does not isolate
the cost of a single instruction or compare against every possible CPU schedule.

Row-first traversal was faster in 51 cases. The results below use it
consistently, including cases where the column-first order won. For an
8192² radius-1 star the two times were 4.79 ms and 8.70 ms, respectively.
The different grid sizes show why a single small in-cache problem is a poor
predictor of performance on large grids.

## Geometric mean throughput ratios by interior side

Each column divides the comparison kernel's median runtime by TVM SME's
row-first median runtime. Values above 1 favor row-first TVM SME.

| Side | vs native | vs TVM CPU | vs TVM SME column-first |
| ---: | ---: | ---: | ---: |
| 256 | 0.949× | 6.93× | 0.98× |
| 512 | 0.949× | 7.42× | 1.04× |
| 1024 | 0.927× | 7.21× | 1.05× |
| 2048 | 0.855× | 6.80× | 1.11× |
| 4096 | 0.825× | 6.98× | 1.43× |
| 8192 | 0.817× | 6.89× | 1.47× |

## TVM SME throughput relative to native ZAStencil

| Stencil | 256² | 512² | 1024² | 2048² | 4096² | 8192² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Star r1 | 0.882× | 1.028× | 1.026× | 0.786× | 1.076× | 1.150× |
| Star r2 | 1.015× | 1.001× | 1.027× | 0.793× | 0.936× | 0.973× |
| Star r3 | 0.992× | 0.957× | 0.950× | 0.749× | 0.857× | 0.913× |
| Star r4 | 0.902× | 0.882× | 0.867× | 0.732× | 0.821× | 0.779× |
| Star r5 | 0.770× | 0.761× | 0.755× | 0.750× | 1.046× | 1.140× |
| Box r1 | 1.059× | 1.058× | 1.049× | 1.751× | 0.898× | 0.890× |
| Box r2 | 0.993× | 0.968× | 0.879× | 0.780× | 0.658× | 0.627× |
| Box r3 | 0.948× | 0.898× | 0.865× | 0.799× | 0.630× | 0.596× |
| Box r4 | 1.001× | 0.990× | 0.942× | 0.823× | 0.703× | 0.628× |
| Box r5 | 0.966× | 0.980× | 0.954× | 0.906× | 0.754× | 0.698× |

## Measurement protocol

- Apple M4 Max, macOS arm64, 512-bit streaming vectors. One host thread
  with user-interactive QoS and no core pinning. TVM base `3102b6a` with
  TIRx base `f43b303` and local SME changes. TVM used LLVM 22.1.5 targeting
  `apple-m4`. Native ZAStencil `d7f6c96` used Apple Clang 21.0.0 with
  `-O3 -march=native+sme2`.
- One grid evaluation per invocation. Both paths run inside one C timing loop
  using a monotonic clock. TVM includes its packed ABI checks and the streaming
  length guard. Compilation, data generation, coefficient packing, correctness
  checks and Python dispatch are outside the timed sections.
- Per case, each implementation warms up for at least 30 ms. The harness
  rotates execution order and measures five windows of at least 60 ms per
  implementation. A sample is the mean per-call time in one window. Large
  grids can take a whole window or longer in one invocation. The report
  compares medians of five samples. Results reflect this run and include
  scheduling and thermal variation. Small differences may be noise.
- Inputs use a deterministic seed per radius and asymmetric
  FP32 weights. Full output comparisons use absolute tolerance 0.00005 and
  relative tolerance 0.00001. The native comparison uses each program's own
  dispatch. Some stencils use different algorithms, as described in the
  [schedule notes](README.md#what-the-schedule-does).

[Median times and effective throughput](zastencil_medians.txt) ·
[All 300 timing rounds](zastencil_samples.txt) ·
[Reproduction commands](README.md#reproducing-the-measurements)

Benchmark data files use comma-separated values with a header row and a
`.txt` extension to comply with TVM’s file-type checks.
