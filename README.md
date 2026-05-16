# Determinism Project — B-Tree FSM with SPRS Compiler & NoC

> **Deterministic hardware reduction of floating-point B-Tree traversals on FPGA, co-designed with a software compiler/tournament framework.**

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [RTL Design](#rtl-design)
4. [Compiler & Tournament Framework](#compiler--tournament-framework)
5. [FPGA Target & Constraints](#fpga-target--constraints)
6. [Simulation & Testbenches](#simulation--testbenches)
7. [Vivado Project](#vivado-project)
8. [IEEE Report](#ieee-report)
9. [Prerequisites](#prerequisites)
10. [Quick Start](#quick-start)

---

## Project Overview

This project implements a **deterministic B-Tree Reduction FSM** on an FPGA, where each tree node performs a **64-bit floating-point addition (fp64_add)** across a Network-on-Chip (NoC) interconnect. The design is paired with a Python-based **SPRS (Spatial Routing & Scheduling) compiler** that automatically maps, schedules, and validates the hardware through a multi-phase algorithm tournament.

### Key Contributions

| Area | Description |
|------|-------------|
| **RTL** | SystemVerilog B-Tree FSM (`btree_fsm_fast.sv`) with custom ISA (v4.1), 96-bit NoC packets, 16-bit DMEM addressing |
| **Floating Point** | IEEE-754 double-precision adder (`fp64_add.sv`) synthesized for FPGA |
| **NoC** | Fully custom Network-on-Chip: router, network interface, link TX, synchronous FIFO |
| **Compiler** | SPRS compiler library (`sprs_core.py`) — 18 assignment × 10 routing × 122 refinement algorithms |
| **Tournament** | Automated multi-phase hardware/software co-evaluation (`sprs_tournament.py`) with Vivado cycle-accurate validation |
| **FPGA** | Nexys A7-100T (Xilinx Artix-7), implemented in Vivado 2023.1 |

---

## Repository Structure

```
Determinism_Project_Repo/
│
├── README.md                        ← This file
│
├── rtl/
│   ├── src/                         ← All synthesizable RTL sources
│   │   ├── btree_pkg.sv             ← Shared parameters, types, opcodes (ISA v4.1)
│   │   ├── btree_fsm_fast.sv        ← Main B-Tree Reduction FSM (top design)
│   │   ├── fp64_add.sv              ← IEEE-754 fp64 adder
│   │   ├── noc_pkg.sv               ← NoC shared types & parameters
│   │   ├── noc_system.sv            ← Full NoC system integration
│   │   ├── noc_router.sv            ← NoC router
│   │   ├── noc_ni.sv                ← Network Interface
│   │   ├── noc_link.sv              ← NoC link layer
│   │   ├── link_tx.sv               ← Link transmitter
│   │   ├── sync_fifo.sv             ← Synchronous FIFO
│   │   ├── top_fpga_interactive_g2.sv ← Top-level: 2-GPU interactive config
│   │   └── top_fpga_interactive_g4.sv ← Top-level: 4-GPU interactive config
│   │
│   ├── testbench/
│   │   ├── tb_interactive_g2_fadd.sv  ← Testbench: 2-node fp64 add verification
│   │   └── tb_interactive_g4_fadd.sv  ← Testbench: 4-node fp64 add verification
│   │
│   └── constraints/
│       └── nexys_a7.xdc             ← Vivado XDC pin/timing constraints (Nexys A7)
│
├── compiler/
│   ├── sprs_core.py                 ← SPRS compiler library (Stage 1–4 algorithms)
│   ├── sprs_tournament.py           ← Tournament driver v8.0 (Phase 1 & Phase 2)
│   └── TOURNAMENT_README.md         ← Detailed tournament usage guide
│
├── docs/
│   └── IEEE_Report.pdf              ← Full IEEE-format project report
│
└── vivado_project/
    └── btree_interactive_xpr.zip    ← Complete Vivado archived project (re-openable)
```

---

## RTL Design

### B-Tree FSM (`btree_fsm_fast.sv`)

The core FSM implements a deterministic binary tree reduction protocol where each node:
1. **Generates** operands from local DMEM
2. **Computes** via the `fp64_add` unit
3. **Sends** results to parent nodes over the NoC (RDMA-Push, v8)

**ISA v4.1 Opcodes:**

| Opcode | Value | Description |
|--------|-------|-------------|
| `OP_NOP` | `4'h0` | No operation |
| `OP_GENERATE` | `4'h1` | Load operands from DMEM |
| `OP_COMPUTE` | `4'h2` | Execute fp64 ALU op |
| `OP_SEND` | `4'h3` | Transmit result via NoC |

**Key Parameters (btree_pkg.sv):**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `DMEM_DEPTH` | 512 | Data memory entries |
| `IMEM_DEPTH` | 512 | Instruction memory entries |
| `TX_BUF_DEPTH` | 8 | Transmit buffer depth |
| `TIMEOUT_MAX` | 10,000 | Cycle timeout limit |
| `WATCHDOG_MAX` | 20,000 | Watchdog reset threshold |

### Network-on-Chip

The NoC stack (`noc_system.sv` → `noc_router.sv` → `noc_ni.sv` → `noc_link.sv`) carries **96-bit packets** with a `dest_gpu` field, enabling multi-node tree topologies. The `sync_fifo.sv` provides backpressure at each router port.

### Floating-Point Unit (`fp64_add.sv`)

A pipelined IEEE-754 double-precision adder integrated directly into each tree node's compute stage. ALU operation is encoded in the instruction's `aux` field (3 bits).

---

## Compiler & Tournament Framework

Located in `compiler/`. See `TOURNAMENT_README.md` for full details.

### SPRS Compiler (`sprs_core.py`)

Maps logical B-Tree computations onto physical FPGA node resources using a 4-stage pipeline:

- **S2 — Assignment** (18 methods): HEFT, RecBisect, MLfm, DKway, etc.
- **S3 — Routing/Mapping** (10 methods): Identity, HopMin, TreeMatch, etc.
- **S4 — Refinement** (122 configs): 12 single-stage + 110 double-stage combinations

### Tournament Driver (`sprs_tournament.py`)

Automated co-evaluation engine (v8.0):

```bash
# Phase 1: 180 baseline algorithms → Vivado cycle-accurate validation
python3 sprs_tournament.py --mode phase1

# Phase 2: Full refinement (Phase 1 winners × 122 S4 configs)
python3 sprs_tournament.py --mode phase2

# Quick smoke test (< 15 seconds)
python3 sprs_tournament.py --mode phase1 --smoke --workers 4
```

**Testbench Hashing Deduplication:** Winners that produce identical hardware mappings share simulation results automatically — no redundant Vivado runs.

---

## FPGA Target & Constraints

- **Board:** Digilent Nexys A7-100T
- **FPGA:** Xilinx Artix-7 XC7A100T
- **Tool:** Vivado 2023.1
- **Constraints:** `rtl/constraints/nexys_a7.xdc` (pin assignments + timing)
- **Debug IPs:** Xilinx ILA (u_ila_0) and VIO (u_vio_0) integrated for on-chip probing

---

## Simulation & Testbenches

Two testbenches verify end-to-end fp64 addition across the NoC:

| Testbench | Config | Description |
|-----------|--------|-------------|
| `tb_interactive_g2_fadd.sv` | 2-node | Two-GPU tree reduction, fp64 add |
| `tb_interactive_g4_fadd.sv` | 4-node | Four-GPU tree reduction, fp64 add |

Run in Vivado's xsim:
```tcl
# From Vivado Tcl console (project open):
launch_simulation
run all
```

---

## Vivado Project

The full Vivado project archive is at `vivado_project/btree_interactive_xpr.zip`.

**To reopen:**
1. Unzip `btree_interactive_xpr.zip`
2. Open Vivado 2023.1 → *Open Project* → select `btree_interactive.xpr`
3. If prompted, re-point the compiled library path (`compxlib.xsim_compiled_library_dir`)

---

## IEEE Report

The full project report (IEEE format) is at `docs/IEEE_Report.pdf`. It covers:
- Architecture motivation and design decisions
- ISA specification and FSM state diagram
- NoC topology and packet format
- Compiler algorithm taxonomy
- Hardware evaluation results and cycle counts

---

## Prerequisites

### RTL / FPGA
- Vivado 2023.1 (or later)
- Nexys A7-100T board (for hardware demo)

### Compiler / Tournament
| Component | Specification |
|-----------|--------------|
| CPU | Intel Xeon W-2295 @ 3.00 GHz (18C/36T) recommended |
| RAM | 64 GB DDR4 recommended |
| OS | Linux |
| Python | 3.8+ |
| Vivado | `/home/snu/Vivado/2023.1/bin` (path hardcoded in `sprs_tournament.py` — update if different) |

---

## Quick Start

```bash
# 1. Clone / unzip this repository
unzip Determinism_Project_Repo.zip
cd Determinism_Project_Repo

# 2. Open Vivado project
unzip vivado_project/btree_interactive_xpr.zip
# → Open btree_interactive/btree_interactive.xpr in Vivado 2023.1

# 3. Run smoke test of compiler tournament
cd compiler
python3 sprs_tournament.py --mode phase1 --smoke --workers 4

# 4. Read the report
open docs/IEEE_Report.pdf
```

---

*Project by: B-Tree FSM + SPRS Compiler Team — Vivado 2023.1 | SystemVerilog | Python 3*
