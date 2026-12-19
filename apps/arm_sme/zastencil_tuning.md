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

# What limited TVM ZAStencil on the M4 Max?

The same S-TIR loop schedule reached **103.5% of native throughput** after
changing the tensorized implementation. It reached at least 95% in **54 of
60** cases and matched or beat native in 34. The original implementation
reached 87.8% and cleared the threshold in 23 cases in this run. The
[earlier run](zastencil_results.md) measured 88.5% and 24 cases.

The paired speedup over the original TVM implementation was **1.179×**
by geometric mean. 55 cases had a faster or equal median. Both versions
passed the full native output comparison on all 60 cases.

| Interior side | Original vs native | Tuned vs native | Tuned vs original | Cases ≥95% |
| --- | ---: | ---: | ---: | ---: |
| 256² | 92.6% | 102.8% | 1.110× | 5 → 7 |
| 512² | 97.8% | 105.1% | 1.075× | 7 → 7 |
| 1024² | 94.5% | 107.7% | 1.139× | 6 → 10 |
| 2048² | 79.3% | 98.6% | 1.244× | 0 → 10 |
| 4096² | 82.0% | 102.1% | 1.245× | 2 → 10 |
| 8192² | 82.1% | 104.9% | 1.278× | 3 → 10 |
| All | 87.8% | 103.5% | 1.179× | 23 → 54 |

## From schedule to instructions

The original [scalar stencil and schedule](zastencil.py) already used
`split`, `reorder` and `tensorize`. The first two select tile boundaries and
traversal order. Tensorization replaces an entire inner tile with a registered
implementation. Once that happens the schedule has no explicit scalar loops
left inside the tile to optimize. Address overlap, lookahead and ZA transfers
depend on the selected implementation. The same tile sizes, row-first order,
coefficient layouts and arithmetic families were used for both TVM versions.

1. **Reuse overlapping windows.** The original kernel requested a full
   four-vector load at every horizontal offset. For radius 5 that means 11
   loads of 64 FP32 values for one horizontal window. The new kernel loads
   the center and five left shifts, then a predicated five-lane tail. It
   constructs all five right shifts with `T.sme.slide` (EXT). That cuts
   requested input lanes from 704 to 389 for this window. Cache lines can
   overlap, so the reduction in DRAM traffic cannot be inferred from this count.
2. **Fetch future rows.** Large dense FMOPA tiles originally requested L1
   prefetches at `min(p + 10, 15 + 2*r)`. The last eleven iterations all
   targeted the last input row of the current tile. The new implementation
   issues `T.sme.prefetch` with PLDL2KEEP for rows 16 ahead, crossing tile
   boundaries. The parent input extent, stride and tile offset guard the
   future row. At the bottom edge it falls back to the current row. The final
   hint on the right uses only the halo lanes. Direct FMLA tiles originally
   had no explicit lookahead.
3. **Group output transfers.** Each large 16 × 64 FMOPA tile originally
   read 64 separate ZA slices and issued 64 single-vector non-temporal stores.
   `T.sme.read4` reads groups of four rows. Reassembling the four column
   tiles with `get4` allows 16 grouped reads and 16 `store4_nt` operations.
   This leaves the byte count unchanged and can require register moves.

These are reusable TIRx operations applied inside ordinary TVM tensor
intrinsics. The policy is specialized for this machine. The schedule does
not automatically infer SME data movement for arbitrary stencils. The native
reference uses related techniques in `src/box2d_r3_fp32.c` and
`src/star2d_r5_fp32.c`. Native dispatch can also select a different algorithm,
including a transposed outer product for smaller wide stars.

## Controlled experiments

Median microseconds per grid, lower is faster. Each column starts from the
original implementation. Shift enables lane reuse. Store enables grouped
output transfers. Both enables those two together. Local L2 changes just the
hint level of the old tile-local prefetch. Ahead L1 and Ahead L2 both use the
new guarded address computation and differ only in hint level. Tuned uses the
default policy.

| Case | Native | Original | Shift | Store | Both | Local L2 | Ahead L1 | Ahead L2 | Tuned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Star r3 512² | 22.24 | 22.91 | 20.73 | 22.93 | 19.78 | 27.72 | 27.76 | 27.76 | 22.49 |
| Star r3 4096² | 1931.66 | 2268.00 | 2112.00 | 2252.37 | 2123.86 | 2255.33 | 2282.70 | 2288.44 | 1961.42 |
| Star r5 512² | 29.62 | 38.83 | 30.87 | 38.50 | 35.61 | 43.59 | 43.18 | 43.50 | 35.90 |
| Star r5 4096² | 3405.28 | 3214.68 | 3010.30 | 3218.00 | 3017.60 | 3218.05 | 3372.50 | 3372.83 | 3016.55 |
| Box r3 512² | 41.76 | 43.22 | 43.69 | 45.10 | 43.85 | 43.33 | 45.22 | 45.24 | 43.87 |
| Box r3 4096² | 3733.00 | 5435.67 | 5106.83 | 5200.00 | 5025.33 | 5228.83 | 3589.53 | 3634.41 | 3431.67 |
| Box r5 512² | 89.17 | 82.71 | 82.29 | 83.03 | 89.16 | 83.49 | 83.37 | 82.36 | 87.50 |
| Box r5 4096² | 5601.27 | 8166.50 | 7030.33 | 7310.67 | 6997.67 | 7246.33 | 5819.45 | 5883.45 | 5602.82 |

Only the large boxes here use grouped output and the old local prefetch.
Ahead hints start at 2048². The tuned policy skips hints on stars of radii
1 and 5 from 4096² after preliminary trials. Small grids and some star
columns therefore repeat identical kernels and show measurement variation.

For the 4096² radius-3 box, moving to the guarded 16-row lookahead
with L1 reduced the time from 5.44 to 3.59 ms. Changing only the cache
level reduced it to 5.23 ms. Ahead L2 took 3.63 ms. The radius-5 box
showed the same ordering. The main gain comes from the new prefetch
addresses and timing. The experiments do not establish a general advantage
for L2 over L1. Grouping stores alone had a smaller effect.

For the 512² radius-5 star, the shift-only kernel took 30.87 µs compared
with 38.83 µs originally. The tuned version selects the same implementation
at that size. It took 35.90 µs in this experiment and 30.99 µs in the
full sweep. Those differences between identical kernels limit precision.
The 4096² radius-3 star also shows an interaction. Ahead L2 alone barely
changed the time, yet combining it with shifts beat shifts alone.

I compared emitted machine instructions for eight representative baseline
kernels with the saved pre-tuning source. All eight matched after excluding
debug directives. At 4096² the radius-3 box kept 28 static FMOPA instructions
in the input-row loop. Its explicit store sequence went from 64 STNT1W
instructions to 16. At 512² the radius-5 star kept 336 static FMLA instructions
while LD1W fell from 216 to 152. These are assembly counts. No hardware
performance counters were sampled, so the experiments identify effective
code changes without measuring exact memory stalls or cache miss rates.

## Each tuned result relative to native

| Stencil | 256² | 512² | 1024² | 2048² | 4096² | 8192² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Star r1 | 125.4% | 137.7% | 137.8% | 97.9% | 107.0% | 114.0% |
| Star r2 | 120.6% | 123.0% | 122.7% | 101.3% | 97.9% | 98.4% |
| Star r3 | 113.3% | 118.7% | 114.3% | 100.4% | 98.6% | 100.0% |
| Star r4 | 85.2% | 93.4% | 105.2% | 98.5% | 100.3% | 98.6% |
| Star r5 | 89.6% | 95.2% | 97.1% | 96.9% | 113.0% | 136.6% |
| Box r1 | 107.1% | 94.4% | 106.2% | 97.1% | 103.3% | 102.7% |
| Box r2 | 97.7% | 105.0% | 101.9% | 96.8% | 105.4% | 102.1% |
| Box r3 | 94.0% | 94.0% | 95.3% | 99.1% | 100.2% | 100.6% |
| Box r4 | 100.8% | 99.9% | 103.1% | 99.3% | 100.8% | 100.6% |
| Box r5 | 101.3% | 99.2% | 99.8% | 99.3% | 95.4% | 100.5% |

### Sensitivity to timing variation

Across seven individual rounds, 52 to 55 cases reached 95%.
54 reached it in at least five rounds. Those counts use paired
single-window ratios. The headline uses ratios of medians. The OS can
move the thread between cores. Threshold crossings within a few percentage
points deserve caution.

The following cases fell below 95% of native or had a slower median than
the original TVM version. Times are in microseconds.

| Case | Native | Original | Tuned | vs native | vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Star r1 8192² | 5537.50 | 4848.87 | 4856.87 | 114.0% | 99.8% |
| Star r4 256² | 6.65 | 7.88 | 7.81 | 85.2% | 100.9% |
| Star r4 512² | 27.41 | 30.28 | 29.35 | 93.4% | 103.2% |
| Star r5 256² | 7.09 | 9.52 | 7.92 | 89.6% | 120.2% |
| Box r1 256² | 3.65 | 3.36 | 3.41 | 107.1% | 98.6% |
| Box r1 512² | 14.65 | 13.67 | 15.52 | 94.4% | 88.1% |
| Box r2 256² | 6.90 | 7.02 | 7.06 | 97.7% | 99.5% |
| Box r3 256² | 9.07 | 9.56 | 9.64 | 94.0% | 99.1% |
| Box r3 512² | 36.91 | 40.52 | 39.28 | 94.0% | 103.2% |

### Rechecking the smallest grids

A separate [nine-round repeat](zastencil_recheck.txt) covered all six
misses plus two neighboring cases. Four misses crossed back above 95%.
The 256² radius-5 star remained at 90.0% and the 512² radius-3 box at
94.1%. This repeat leaves the full sweep unchanged. The [individual
samples](zastencil_recheck_samples.txt) include the small radius-1 box
where the two TVM variants select identical code. Its apparent regression
highlights the timing uncertainty for short kernels.

The two persistent gaps warrant different follow-up experiments. The
small radius-5 star uses grouped FMLA where native dispatch chooses an
outer product. Testing a prepacked transpose path would isolate the effect
of that choice. The radius-3 box uses an alternating ZA ring in both
implementations. A useful next comparison would vary the interleaving of
loads, shifts and FMOPA within each eight-row band.

## Reproduction

Use the [build instructions](README.md) and the TVM environment. The
reference checkout is ZAStencil `d7f6c96` next to the TVM directory.
Run from the TVM repository root.

```sh
cd apps/arm_sme
python benchmark_zastencil.py --sizes 256 512 1024 2048 4096 8192 \
  --variants baseline sme --repeats 7 --window .075 \
  --samples paired_samples.csv > paired.csv
python benchmark_zastencil.py --sizes 512 4096 --kinds star box --radii 3 5 \
  --variants baseline shift store both local_l2 ahead_l1 prefetch sme \
  --repeats 5 --window .06 --samples ablation_samples.csv > ablation.csv
python benchmark_zastencil.py --sizes 256 512 --kinds star --radii 4 5 \
  --variants baseline sme --repeats 9 --window .09 --samples star_samples.csv > star.csv
python benchmark_zastencil.py --sizes 256 512 --kinds box --radii 1 3 \
  --variants baseline sme --repeats 9 --window .09 --samples box_samples.csv > box.csv
```

- Apple M4 Max, macOS arm64, 512-bit streaming vectors. TVM `3102b6a`,
  TIRx `f43b303` with local changes, LLVM 22.1.5 targeting apple-m4.
  Native C was built with Apple Clang 21.0.0 and `-O3 -march=native+sme2`.
- One thread with user-interactive QoS, no pinning. Each kernel uses the
  same data and C monotonic timer. Time includes TVM's packed entry and
  vector-length check. Compilation, input generation and explicit coefficient
  packing are excluded. Native uses its own `w_zastencil` dispatch.
- For each case the benchmark checks all outputs with asymmetric FP32 weights
  (absolute tolerance 5e-5, relative 1e-5), warms up for 30 ms per kernel,
  then rotates execution order. Each sample is mean time per call in one
  window. Each kernel's median is computed independently. Relative throughput
  divides native time by TVM time. The geometric mean gives every case equal
  weight. Choices were fixed before the sweep. No per-case best time was selected.
- [Paired medians](zastencil_paired.txt) and [all paired samples](zastencil_paired_samples.txt)
  cover the full sweep. [Experiment medians](zastencil_ablation.txt) and
  [experiment samples](zastencil_ablation_samples.txt) cover the eight controls.

Benchmark data files use comma-separated values with a header row and a
`.txt` extension to comply with TVM’s file-type checks.
