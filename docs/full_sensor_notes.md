# Full-sensor (two-board) analysis: working notes

**Status: work in progress.** The full-sensor reduction is not yet fully
understood. These notes collect what has been measured, what is inferred,
and what is still open, so that the next round of work starts from it
rather than from scratch. Add to them; do not delete old entries that
turned out wrong - mark them, with the date and what replaced them.

The older notes live in the code itself and are kept there: the
docstring of `calculate_and_save_timestamp_differences_full_sensor_alt_clean`
and the comments of its helpers in `src/daplis/functions/delta_t.py`,
the entries in `CHANGELOG.md`, and the full-sensor findings of
`audit/CODE-AUDIT-2026-12-10.md` (section 1b). Where these notes
contradict an older comment, the comment has a dated note next to it.

Hardware of all measurements below: daughterboard B7d, motherboards #28
(left half, board 1) and #29 (right half, board 2, side "23"), firmware
2212b, shared external clock, no shared trigger, Ne lamp.

How solid each statement is: **measured** (straight from the data),
**inferred** (from the data through a stated model), **hypothesis**
(fits the data, not tested).

---

## 1. The board-to-board offset

Each FPGA has its own free-running 133.33 MHz absolute-timestamp counter
(7.5 ns per tick), restarted whenever the FPGA is configured. For one
instant, board-2 counter minus board-1 counter is

    Delta = phi + N * half_cycle + tau_d

| Part | What it is | How it is found | How solid |
|---|---|---|---|
| `phi` | difference of the two boards' places on the half-cycle grid | file-start ticks modulo the half-cycle (533 333 ticks for an 8 ms cycle), exact to a tick | measured |
| `N` | whole number of half-cycles (4 ms) | the lag with most photon pairs ("pair density"); checked with the 100 Hz lamp flicker and by the HBT peak | measured, right in every block tested (6) |
| `tau_d` | residual delay of the photon times between the boards: where the HBT peak sits relative to `phi + N * half_cycle` | the coincidence peak | measured, takes 3 values (section 3) |

- The absolute offset is new after every FPGA configuration or power
  cycle; that does not matter, `phi` and `N` come from each run's own
  headers and photons. (measured)
- Sign convention throughout: differences are `t_board2 - t_board1 - offset`.

## 2. The grid does not wander, it jumps (2026-12)

The older code comment (in `locate_segment`) expected the two boards'
acquisition starts to "slowly walk" around the half-cycle grid, because
"the boards make their own acquisition period from their own clock".
On B7d #28/#29 with the shared clock this was **not** seen:

- 2026-12-22, two runs of 500 files each: each board's file-start residue
  was one value for all 500 files. (measured)
- 2026-12-21: #29's residue jumped by 25 ticks after file 0 and by 23
  ticks between files 300 and 301 (72 953 -> 72 930); #28 changed only at
  the counter restart between files 200 and 201. The jumps came after
  pauses in the acquisition. (measured)
- The coincidence peak moves with the jump, **by the jump minus one
  2.5 ns step**: files 201-300 put the peak at +127.66 ns and files
  301-500 at -42.29 ns relative to one offset, 169.95 ns apart = 23 x 7.5
  ns - 2.5 ns. Line 118 shows the same (+127.49 / -42.47 ns). (measured)
- With one offset per stretch (the code before this branch), the peak of
  the minority block lands 170 ns away and only dilutes the other: this is
  why 2026-12-21 stretch 2 seemed to have lost its contrast (C 12 % and
  14 % at -47.4 ns). With the grid phase taken per block both blocks are
  at full two-board contrast: line 20 C = 53 +- 10 % (files 201-300) and
  44 +- 8 % (files 301-500). (measured)
- The `phase_wander_ps` the old code reported for 2026-12-21 stretch 2,
  86 250 ps, is half of that 23-tick jump: the "wander" was the jump.

**Consequence for the analysis:** cut each stretch wherever either
board's grid residue changes, and locate every block on its own. Done on
branch `full_sensor_update` (`_grid_blocks`).

## 3. tau_d takes three values, 2.5 ns apart

Peak position (line 20 / line 118) relative to each block's own
`phi + N * half_cycle`, 3x3 pixels of one line pooled:

| Configuration | Files | tau_d line 20 (ns) | line 118 (ns) |
|---|---|---|---|
| 2026-09-07 (640 nm line, other pixels) | 210400-211899 | -47.81 | - |
| 2026-12-21, files 1-200 | stretch 1 | -47.39 +- 0.04 | -47.47 +- 0.13 |
| 2026-12-21, files 201-300 | stretch 2, before the jump | -44.83 +- 0.03 | -45.01 +- 0.09 |
| 2026-12-22, laptop run | 1700-2199 | -44.83 +- 0.02 | -45.04 +- 0.04 |
| 2026-12-21, files 301-500 | stretch 2, after the jump | -42.29 +- 0.03 | -42.47 +- 0.06 |
| 2026-12-22, slow-PC run | 1200-1699 | -42.33 +- 0.04 | -42.52 +- 0.04 |

- Three values, two configurations each; steps 2.56 and 2.54 ns
  (+- 0.05). The laptop run and 2026-12-21 files 201-300 agree to 4 ps.
  (measured)
- 2.5 ns is one period of the 400 MHz TDC clock (2500/140 ps per TDC bin
  x 140), and the 7.5 ns counter tick is exactly three such periods.
  **Hypothesis (untested):** every start of the counter grid locks to one
  of the three TDC-clock phases, so tau_d can only take these three
  values. A grid jump can change the phase as well (section 2).
- Line 118 sits 0.1-0.2 ns lower in dt than line 20 in every block: a
  per-pixel delay, stable across configurations. (measured)
- The search window for the peak can therefore be small: +-1 ns around
  each of the three values (`expected_delays_ps`, section 6). Other
  boards, cables or offset calibrations need their own values.
- How strict the expected-delay test is (2026-12-27): 60 places of
  100 ps (3 delays x +-1 ns), false-alarm probability 1e-3 for the whole
  test. The lag the pair density ranks first gets half of that budget,
  the next four share the rest (threshold ~4.5 sigma for the first lag).
  With an even split over five lags the 2026-12-21 files 1-200 peak (the
  weakest block: line 20, C ~39 %) reached 4.7 sigma against 4.8 needed,
  while no wrong lag passed 2.8 sigma.

## 4. The peak: two boards against one

Reference: **2026-12-22, #28 only, both beams**
(`D:\LinoSPAD2\Data\B7d\2026.12.22\#28 only both beams\#28 only both beams`,
files 600-1099), with a delay that puts the HBT peak at -25 ns, clear of
the crosstalk peak at 0. **Do not use 2026-04-27 as a reference:** it had
no delay, its HBT peak sat on the crosstalk peak and the contrast was
smeared.

| | Line 20 | Line 118 |
|---|---|---|
| One board (500 files) | C 60.9 +- 3.6 %, sigma 112 +- 8 ps | C 55.4 +- 6.3 %, sigma 131 +- 17 ps |
| Two boards, laptop (500 files) | C 37.2 +- 3.4 %, sigma 155 +- 16 ps | C 37.0 +- 4.8 %, sigma 244 +- 37 ps |
| Two boards, slow PC (500 files) | C 25.5 +- 4.2 %, sigma 204 +- 39 ps | C 42.9 +- 6.9 %, sigma 205 +- 38 ps |

- Peak area C x sigma, two boards over one board: 0.76-1.25, consistent
  with 1 at 15-30 % errors. The two-board peak is lower because it is
  wider, not because coincidences are lost. (inferred from fits)
- Extra width ~100 ps in quadrature, all four widths 1.8-2.8 standard
  errors above one board. Per-pixel peak positions agree to ~+-0.1 ns and
  quarters of the run show no trend, so neither pooling nor a drift during
  the run explains it. Cause open (cross-board clock jitter?).
- The daplis Gaussian fit does not "miss the tip": the top bin sits above
  the fitted maximum by 0.3-0.6 sqrt(N) on average for an exact Gaussian
  with Poisson noise (simulation); measured 0.9 and 1.1, reached in 14 %
  of simulations. (measured, 2026-12-22 reference)
- Pixel 137 is dark on 2026-12-22, so the line 118 partner is 135-136; a
  `fit_with_gaussian_combine` title "135-137" covers only the pairs that
  exist in the feather (missing pairs are skipped with a printout).
- Pooling convention: pool all 3x3 pairs within one spectral line (peak
  against peak); never pool separate lines - compare them.

## 5. Acquisition timing: what depends on the PC

Both boards are read over their own USB3 cable into one PC and both
write to the same drive.

- **Inside a file nothing depends on the PC:** cycles are exactly
  1 066 666 ticks (8 ms) apart on both boards. A few cycles take 12 ms (a
  skipped half-cycle): 3 per board on the slow PC, 5-7 on the laptop; most
  hit both boards at the same cycle. Photon times use each cycle's own
  absolute timestamp, so these need no handling. (measured)
- **Between files the PC sets the dead time**, and with it whether the
  boards stay in step (both boards' file starts, from the headers):

  | | Slow PC (2026-12-22) | Laptop (2026-12-22) | 2026-12-21 |
  |---|---|---|---|
  | File size per board | 117 MB (450 timestamps) | 117 MB | 78 MB (300 timestamps) |
  | Gap between files | 1.10 s (1.97 s for the first 115 files) | 0.128 s | 0.67 s |
  | Spread of the gap difference between boards | 76 ms | 4 ms | 65-114 ms |
  | File-start drift over the run | -2.8 s at file 200, -4.0 s at the end | < 0.08 s | up to 2 s |
  | Acquisition overlap | 54 % | 74 % | 48 % |

- On the slow PC the gap grows with the file size (0.67 s for 78 MB,
  1.10 s for 117 MB, if 2026-12-21 was taken on it): the write to the
  shared drive is the likely limit. The laptop writes 2 x 117 MB in
  0.13 s. (inferred; disk throughput not measured directly)
- The slow PC kept both boards in step for 115 files with 1.97 s gaps,
  then drifted once the gaps fell to ~1.1 s: the software can keep the
  boards in step, and stopped doing so. Cause open.
- **The half-cycle phase is the remaining loss, on any PC.** Each board
  opens its 4 ms window in either half of its 8 ms cycle, chosen anew at
  every file start (about 250 of 499 file starts change it, on each
  board). In files where the two boards picked opposite halves they
  acquire in turns: ~1 % overlap, no coincidences. Laptop: 127 of 500
  files lost this way; 2026-12-21 stretch 1: 97 of 201. The earlier
  explanation of the overlap loss ("files interleave") was wrong
  (2026-12-22). (measured)
- Advice so far: acquire on a PC with a fast NVMe drive (not the system
  disk), exclude the data folder from the virus scanner, and read the
  file headers after every run (the new code reports per block how many
  files share the half-cycle). The half-cycle phase needs both boards'
  files started together in the same half of the cycle (software or
  firmware).

## 6. How to run the analysis now (branch `full_sensor_update`)

```python
from daplis.functions import delta_t, fits

# brightest line first: locate every block, test the known tau_d values
result = delta_t.calculate_and_save_timestamp_differences_full_sensor_alt_clean(
    path,
    pixels=[[19, 20, 21], [479, 480, 481]],   # 3x3 of one line
    rewrite=True,
    daughterboard_number="B7d",
    motherboard_number1="#28",
    motherboard_number2="#29",
    firmware_version="2212b",
    include_offset=True,
    expected_delays_ps=(-47.4e3, -44.8e3, -42.3e3),
)
# result["offsets_file"] -> '<name>_offsets.json' next to the feather.
# Copy it aside before reducing another line into the same folder.

# other lines of the same run: reuse the offsets, no search
delta_t.calculate_and_save_timestamp_differences_full_sensor_alt_clean(
    path, pixels=[[117, 118, 119], [379, 380, 381]], rewrite=True,
    daughterboard_number="B7d", motherboard_number1="#28",
    motherboard_number2="#29", firmware_version="2212b",
    include_offset=True, offsets_file=saved_offsets_json,
)
```

1. Read `result["segments"]`: one entry per block, with its grid
   residues, where the offset came from ("expected delay", "coincidence
   peak", or "pair density" = not confirmed), and how many files shared
   the half-cycle (`files_same_half`, `acquiring_together`).
2. With `centre_on_peak` (default) a confirmed peak is saved at 0; fit it
   with `fits.fit_with_gaussian_full_sensor(..., center=0)`. If no peak was
   confirmed the differences sit around the grid offset and the peak, if
   any, at tau_d: pass `center=-45e3` with a window of +-5 ns.
3. A weaker line can have its own blind maximum on a noise spike; reuse
   the brighter line's offsets (`offsets_file`) and fit at that position.
4. `skip_opposite_files=True` skips the files whose boards acquired in
   opposite half-cycles: no coincidences lost, less unpacking.

### Checked on real data (2026-12-27)

2026-12-21 run, reduced with the branch code from the raw files
(`include_offset=True`, `timestamps=300`):

| | Old code (one offset per stretch) | Branch code (per block) |
|---|---|---|
| Blocks | 2 stretches | 4 blocks: file 0 / files 1-200 / 201-300 / 301-500 |
| Line 20, peak confirmed | no (pair density in both stretches) | yes, at expected delays: -47.22 ns (4.7 sigma, needs 4.6), -44.93 ns (6.4), -42.30 ns (5.1) |
| Line 20, whole run, blocks centred and pooled | C 21.5 +- 6.1 %, sigma 96 +- 32 ps | C 33.7 +- 4.5 %, sigma 197 +- 31 ps |
| Line 118, whole run, offsets reused from line 20 | C 28 +- 10 % (stretch 1), 14 +- 10 % (stretch 2) | C 33.8 +- 6.7 %, sigma 253 ps, centre -168 +- 57 ps |
| Wander reported for stretch 2 | 86 250 ps (the 23-tick jump) | 3 750 ps per block (half a tick) |
| Files in the same half-cycle | not reported | 103/200, 62/100, 97/200 (overlap 48 %, 58 %, 45 %) |

- File 0 is a block of its own (#29 on a residue 25 ticks off); its offset
  is unconfirmed, so it is left out of the table.
- The pooled peaks are wider than each block's own fit (71-220 ps): the
  blocks are centred on their own fitted positions, which are good to
  tens of ps, and their widths differ. Open whether to centre on the
  expected delay instead.
- With the old even split of the false-alarm budget, files 1-200 were
  not confirmed (4.7 against 4.8); see section 3 for the weighting.

## 7. Open questions and the measurements planned for them

| Question | Measurement |
|---|---|
| Does tau_d only ever take the 3 values? | SPDC runs (signal on one half, idler on the other) over stop/start, FPGA reconfiguration, power cycle, cold start |
| Is the lamp peak HBT, not a fixed-delay artefact? | attenuated CW laser, same singles: nothing at the 3 tau_d values |
| Why is the two-board peak ~100 ps wider? | pulsed laser over both halves: timing response, per-pixel cross-board delays |
| Can every file start in the same half-cycle? | start both boards together, read the overlap from the headers |
| What sets the dead time between files, and why did the slow PC lose step after 115 files? | same run to a RAM disk / NVMe vs the current drive; one board vs two; half the file size |
| Does the blind search ever confirm the lamp peak by itself? | so far no (z 4-13 at the known delay, below its threshold over +-1 us) |

## 8. Where the data and the analysis scripts are (lab PC)

- 2026-09-07: `D:\LinoSPAD2\Data\B7d\2026.09.07\2026.09.07`
- 2026-12-21: `D:\LinoSPAD2\Data\B7d\2026.12.21 Ne both`, per-block
  analysis `hbt_blocks_2026-12-21.py` (cache `hbt_block_pairs_2026-12-21.npz`)
- 2026-12-22 one board: `D:\LinoSPAD2\Data\B7d\2026.12.22\#28 only both beams`,
  `hbt_reference_2026-12-22.py`
- 2026-12-22 two boards: `D:\LinoSPAD2\Data\B7d\2026.12.22\28-29 1st run`
  (slow PC) and `...\both boards 2nd run` (laptop);
  `hbt_two_board_2026-12-22.py`, `acquisition_timing_2026-12-22.py` in
  `D:\LinoSPAD2\Data\B7d\2026.12.22`
- The measurement plan deck: `LinoSPAD2_two-board_HBT_plan_v3.pptx`
  (12.2026 LinoSPAD2 synchro studies, Plan folder).

## 9. Log

- **2026-12-27** - Branch `full_sensor_update`: offset located per block
  of constant grid residue (`_grid_blocks`); optional test at known
  delays (`expected_delays_ps`); offsets written to `<name>_offsets.json`
  and reusable (`offsets_file`); per-block report of files sharing the
  half-cycle, optional `skip_opposite_files`. These notes started.
  Checked on the 2026-12-21 run: all three blocks confirmed at the
  expected delays, line 20 C 21.5 -> 33.7 %, line 118 reduced with the
  line-20 offsets (section 6).
- **2026-12-22** - Two-board runs on the slow PC and the laptop: tau_d
  -42.3 and -44.8 ns; 2.5 ns steps found; grid jump of 2026-12-21 traced;
  PC dead time and half-cycle phase measured; single-board reference
  with a delay recorded. Correction: the overlap loss is the half-cycle
  phase, not files interleaving.
- **2026-12-21** - Two-board Ne run: alt_clean confirmed no peak (pair
  density fallback); peak found at -47.4 ns only by looking where
  2026-09-07 put it; stretch 2 "lost contrast" (explained 2026-12-22).
