# SPRS Tournament v8.0 — Portable Execution Package

## Overview

Self-contained highly-parallel tournament for the SPRS compiler. Evaluates algorithm combinations systematically, then rigorously validates winners through cycle-accurate Vivado hardware simulation.

## Two Primary Working Modes

The tournament is separated into two clean execution modes to break down the massive combinatorial space of compiler algorithms. Both modes automatically orchestrate Vivado validation natively using Testbench Hashing deduplication.

### 1. Phase 1 Mode (`--mode phase1`)
Sweeps exactly 180 baseline algorithms without any refinement:
- **Phase 1 SW**: Evaluates S2 (Assignment) × S3 (Mapping) on all 40 instances.
- **Selection**: Picks the top 15 makespan winners.
- **Phase 3 HW**: Emits testbenches for the winners, hashes them to guarantee uniqueness (skipping redundant runs), and drives Vivado functionally.

### 2. Phase 2 Mode (`--mode phase2`)
Depends on Phase 1 data to iteratively combine unique baseline winners with all Stage 4 refinements:
- **Phase 1 SW**: Evaluates baseline (runs or skips using `--resume`).
- **Phase 2 SW**: Combines unique P1 pairs × 122 S4 Refinement (single and double-staged) on all 40 instances.
- **Selection**: Picks the top 15 refined makespan winners.
- **Phase 3 HW**: Vivado Validation with hashing deduplication for refined winners.

## Advanced Testbench Hashing Deduplication

Instead of redundantly simulating Vivado on algorithms that converge on the same hardware mapping, the orchestrator automatically generates the memory map and instruction sequence for all winners and hashes the SV string (`tb_hash`).
- **Leaders**: If a testbench is unique, its `.sv` is written to disk and simulated.
- **Followers**: If a winner yields an identical algorithm mapping, Vivado simulation is skipped, and it instantly clones the cycle-accurate values from the Leader's run into your `winners.csv` report.

## Directory Structure

```text
tournament_portable/
├── sprs_tournament.py      # Tournament driver v8.0
├── sprs_core.py            # SPRS compiler library
├── rtl/                    # SystemVerilog RTL
│   ├── noc_pkg.sv, btree_pkg.sv...
│   └── top_fpga_interactive_g2.sv
├── README.md
└── results/                # Created at runtime
    ├── summary.csv          # Global: 1 row per instance
    └── <instance>/          # Per-instance folder
        ├── lower_bounds.json   
        ├── sw_results.csv   # Phase 1: 180 rows (S2 x S3)
        ├── s4_results.csv   # Phase 2: winners x 122 S4 configs
        ├── winners.csv      # Top 15 Final winners: SW + HW + Hashes combined
        ├── tb_*.sv          # Unique Winner testbenches
        └── sim_*.log        # Vivado simulation logs
```

## Target Machine Prerequisites

| Component | Specification |
|-----------|--------------|
| CPU | Intel Xeon W-2295 @ 3.00 GHz (18C / 36T) |
| RAM | 64 GB DDR4 |
| OS | Linux |
| Vivado | `/home/snu/Vivado/2023.1/bin` (Hardcoded in py file) |

## Quick Test (< 15 seconds)

Run a rapid end-to-end check spanning compilation to hardware validation on a single micro-topology:
```bash
python3 sprs_tournament.py --mode phase1 --smoke --workers 4
```

## Running the Complete Tournament

### Baseline Benchmark (Phase 1)
```bash
python3 sprs_tournament.py --mode phase1
```
- *Evaluates 7,200 SW permutations $\rightarrow$ Vivado Sims*

### Full Refinement Scale (Phase 2)
```bash
python3 sprs_tournament.py --mode phase2
```
- *Evaluates S4 configurations $\rightarrow$ Vivado Sims*

### Partial Skips
If you only need the massive SW execution logs and want to manually defer Vivian simulations, append `--skip-hw`.
If your power fails mid-swing, append `--resume` to skip already-executed topology blocks.

## Algorithm Definitions
- **S2 (Assignment)**: 18 methods (HEFT, RecBisect, MLfm, DKway, etc.)
- **S3 (Routing/Mapping)**: 10 methods (Identity, HopMin, TreeMatch, etc.)
- **S4 (Refinement)**: 12 base methods ($12_{single} + 110_{double}$ = **122 configs**)

## Internal Data Reporting Fields
The `winners.csv` unifies:
- `asgn_hash`: Tracks spatial assignment identity.
- `tb_hash`: Tracks definitive Instruction sequence memory identity.
- `hw_cycles`, `perf_stall`, `perf_retired`: Vivado's physical outputs. 
