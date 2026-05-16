#!/usr/bin/env python3
"""
sprs_tournament.py — SPRS Tournament v8.0
          Portable edition for Xeon W-2295 workstation

Flow Modes:
  --mode phase1 : Phase 1 Tournament (S2xS3 SW Eval) -> HW Sim for Winners
  --mode phase2 : Phase 2 Tournament (Phase 1 -> S4 Refinement) -> HW Sim for Winners

Features:
  - Global deduplication of testing unique assignments.
  - Testbench (TB) Hashing in Phase 3 to avoid running Vivado for functionally
    identical algorithm results (drastically speeds up HW validation).

Usage:
    python3 sprs_tournament.py --mode phase1          # Full P1 (SW+HW)
    python3 sprs_tournament.py --mode phase2          # Full P2 (SW+HW)
    python3 sprs_tournament.py --mode phase1 --skip-hw  # Phase 1 SW-only
    python3 sprs_tournament.py --resume               # Resume aborted run
"""

import math, time, json, os, sys, argparse, csv, hashlib, statistics, re, subprocess
import multiprocessing, shutil
from collections import defaultdict

from sprs_core import (
    CBTree, HardwareConfig, HW, build_topology,
    STAGE2_METHODS, STAGE3_METHODS, STAGE4_METHODS,
    TEST_INSTANCES, N_INSTANCES,
    precompute_all_instances, get_ctx, _INSTANCE_CACHE,
    _set_eval_deadline, _check_deadline, AlgoTimeout,
    _validate_assignment, is_connected_partition,
    compute_lower_bound, _estimate_imem,
    build_schedule, generate_instructions, emit_sv_testbench,
    ALU_FADD,
)

# ═══════════════════════════════════════════════════════════════
# PLATFORM
# ═══════════════════════════════════════════════════════════════
IS_WINDOWS = (os.name == 'nt')
VIVADO_EXT = ".bat" if IS_WINDOWS else ""
VIVADO_BIN = "/home/snu/Vivado/2023.1/bin"

DEFAULT_SW_WORKERS = 32
DEFAULT_HW_WORKERS = 12
EVAL_TIMEOUT = 1200
SIM_TIMEOUT = 1800

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RTL_DIR = os.path.join(BASE_DIR, "rtl")
RTL_FILES = [
    "noc_pkg.sv", "btree_pkg.sv", "sync_fifo.sv", "link_tx.sv",
    "noc_link.sv", "noc_router.sv", "noc_ni.sv",
    "fp64_add.sv", "btree_fsm_fast.sv", "noc_system.sv"
]
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SW_COLUMNS = [
    'pipeline', 's2', 's3', 's4', 'makespan', 'makespan_sched', 'cp_comm',
    'max_load', 'edge_cut', 'load_imbalance', 'connected', 'valid',
    'max_imem', 'imem_ok', 'n_gpus_used', 'omega', 'ratio_to_omega',
    'time_s', 'error', 'asgn_hash'
]

WINNER_COLUMNS = [
    'rank', 'pipeline', 's2', 's3', 's4', 'makespan', 'makespan_sched',
    'cp_comm', 'max_load', 'edge_cut', 'load_imbalance', 'connected',
    'max_imem', 'imem_ok', 'omega', 'ratio_to_omega',
    'asgn_hash', 'tb_hash',
    'hw_pass', 'hw_cycles', 'perf_stall', 'perf_retired',
    'hw_timeout', 'sim_time_s', 'hw_error', 'unique_hw_sim'
]

SUMMARY_COLUMNS = [
    'instance', 'N', 'G', 'topology', 'omega', 'active_bound',
    'best_pipeline', 'best_makespan', 'best_ratio', 'n_sw_valid',
    'n_winners', 'n_unique_sims', 'n_hw_pass', 'best_hw_cycles',
    'sw_time_s', 'hw_time_s'
]


# ═══════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════

def _fmt_time(s):
    if s < 60: return f"{s:.0f}s"
    if s < 3600: return f"{s/60:.1f}m"
    return f"{s/3600:.1f}h"


def _hash_assignment(asgn, N):
    vals = tuple(asgn[i] if isinstance(asgn, list) else asgn.get(i, 0)
                 for i in range(N))
    return hashlib.sha256(str(vals).encode()).hexdigest()


def _inst_dir(ilabel):
    return os.path.join(RESULTS_DIR, ilabel)


def get_rtl_paths():
    return [os.path.join(RTL_DIR, f) for f in RTL_FILES]


# ═══════════════════════════════════════════════════════════════
# WORKER INIT
# ═══════════════════════════════════════════════════════════════

_W_INSTANCES = None
_W_BOUNDS = None

def _worker_init(instances, bounds):
    global _W_INSTANCES, _W_BOUNDS
    _W_INSTANCES = instances
    _W_BOUNDS = bounds
    precompute_all_instances(instances)


# ═══════════════════════════════════════════════════════════════
# LOWER BOUNDS
# ═══════════════════════════════════════════════════════════════

def compute_and_save_bounds(instances):
    all_bounds = {}
    for n, g, tname, ilabel in instances:
        tree = CBTree(n); topo = build_topology(tname, g)
        ge = min(g, tree.total_nodes)
        lb = compute_lower_bound(tree, ge, topo, HW)
        lb['instance'] = ilabel; lb['N'] = n; lb['G'] = g; lb['topology'] = tname
        idir = _inst_dir(ilabel)
        os.makedirs(idir, exist_ok=True)
        serial = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                  for k, v in lb.items()}
        with open(os.path.join(idir, 'lower_bounds.json'), 'w') as f:
            json.dump(serial, f, indent=2)
        all_bounds[ilabel] = lb
    return all_bounds


# ═══════════════════════════════════════════════════════════════
# SW EVAL WORKER (Unified for Phase 1 and 2)
# ═══════════════════════════════════════════════════════════════

def _eval_pipeline(args):
    s2_id, s3_id, s4_cfg, n, g, tname, ilabel = args
    label = f"{s2_id}|{s3_id}" if not s4_cfg else f"{s2_id}|{s3_id}|{s4_cfg}"
    alu_op = ALU_FADD; hw = HW
    omega = _W_BOUNDS.get(ilabel, {}).get('omega', 1)

    row = dict.fromkeys(SW_COLUMNS, '')
    row.update(pipeline=label, s2=s2_id, s3=s3_id, s4=s4_cfg, makespan=-1,
               makespan_sched=-1, cp_comm=-1, max_load=-1, edge_cut=-1,
               load_imbalance=-1, connected=False, valid=False, max_imem=-1,
               imem_ok=False, n_gpus_used=0, omega=omega, ratio_to_omega=-1,
               time_s=0.0, error='', asgn_hash='')

    t0 = time.time()
    _set_eval_deadline(EVAL_TIMEOUT)

    try:
        tree = CBTree(n); topo = build_topology(tname, g)
        ge = min(g, tree.total_nodes); ctx = get_ctx(tree, topo)

        _, s2f = STAGE2_METHODS[s2_id]
        asgn = s2f(tree, ge, topo, hw)
        if not _validate_assignment(tree, asgn, ge):
            row['error'] = 'S2_bad'; row['time_s'] = round(time.time()-t0, 3)
            return row
        _check_deadline("post-S2")

        _, s3f = STAGE3_METHODS[s3_id]
        mapping = s3f(tree, asgn, ge, topo, hw)
        _check_deadline("post-S3")

        if s4_cfg and s4_cfg != '4a':
            if '+' in s4_cfg:
                a_id, b_id = s4_cfg.split('+')
                _, af = STAGE4_METHODS[a_id]; _, bf = STAGE4_METHODS[b_id]
                ref = af(tree, asgn, ge, topo, hw)
                if _validate_assignment(tree, ref, ge):
                    _check_deadline("post-S4a")
                    ref = bf(tree, ref, ge, topo, hw)
                else:
                    ref = asgn
            else:
                _, s4f = STAGE4_METHODS[s4_cfg]
                ref = s4f(tree, asgn, ge, topo, hw)
            if _validate_assignment(tree, ref, ge):
                asgn = ref
            _check_deadline("post-S4")
            mapping = s3f(tree, asgn, ge, topo, hw)
            _check_deadline("post-remap")

        cp = ctx.fast_cp_comm(asgn)
        ml = ctx.fast_max_load(asgn, ge)
        li = ctx.fast_load_imbalance(asgn, ge)
        ec = ctx.fast_edge_cut(asgn)
        conn = is_connected_partition(tree, asgn, ge)
        n_used = len(set(asgn[i] if isinstance(asgn, list) else asgn.get(i, 0)
                         for i in range(tree.total_nodes)))
        ahash = _hash_assignment(asgn, tree.total_nodes)

        sched = build_schedule(tree, asgn, mapping, ge, topo, hw, alu_op=alu_op)
        ms_sched = sched.makespan
        ms = ms_sched if ms_sched > 0 else max(cp, ml)
        ratio = (ms / omega) if (omega > 0 and ms > 0) else -1

        progs = generate_instructions(tree, topo, sched, hw, alu_op=alu_op)
        max_imem_actual = max(len(progs[gpu]) for gpu in progs) if progs else 0
        _check_deadline("post-codegen")

        row.update(
            makespan=ms, makespan_sched=ms_sched, cp_comm=cp, max_load=ml,
            edge_cut=ec, load_imbalance=round(li, 6), connected=conn,
            valid=True, max_imem=max_imem_actual,
            imem_ok=(max_imem_actual <= hw.imem_depth),
            n_gpus_used=n_used,
            ratio_to_omega=round(ratio, 4) if ratio > 0 else -1,
            asgn_hash=ahash)

        if max_imem_actual > hw.imem_depth:
            row['error'] = f'IMEM overflow: {max_imem_actual}/{hw.imem_depth}'

    except AlgoTimeout:
        row['error'] = 'timeout'
    except Exception as e:
        row['error'] = str(e)[:200]

    row['time_s'] = round(time.time() - t0, 3)
    row['_ilabel'] = ilabel
    return row


def _run_sw_phase(phase_name, work_items, instances, bounds, nw,
                  csv_filename, expected_per_inst, resume=False):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if resume:
        complete = set()
        for inst in instances:
            ilabel = inst[3]
            csv_path = os.path.join(_inst_dir(ilabel), csv_filename)
            if os.path.exists(csv_path):
                try:
                    with open(csv_path) as f:
                        n_rows = sum(1 for _ in f) - 1
                    if n_rows >= expected_per_inst:
                        complete.add(ilabel)
                except:
                    pass
        if complete:
            before = len(work_items)
            work_items = [w for w in work_items if w[6] not in complete]
            print(f"  Resume: {len(complete)} instances complete, "
                  f"{before - len(work_items)} items skipped")

    nr = len(work_items)
    if nr == 0:
        print(f"  All instances already completed.")
        return

    n_inst_todo = len(set(w[6] for w in work_items))
    print(f"  {nr} items ({n_inst_todo} instances) on {nw} workers")

    inst_rows = defaultdict(list)
    ts = time.time(); dc = 0; n_ok = 0

    with multiprocessing.Pool(processes=nw, initializer=_worker_init,
                              initargs=(instances, bounds)) as pool:
        for row in pool.imap_unordered(_eval_pipeline, work_items, chunksize=4):
            dc += 1
            ilabel = row.pop('_ilabel', '')
            inst_rows[ilabel].append(row)
            if row.get('valid'):
                n_ok += 1

            step = max(1, nr // 40)
            if dc % step == 0 or dc == nr:
                elapsed = time.time() - ts
                rate = dc / max(elapsed, 0.01)
                eta = (nr - dc) / max(rate, 0.001)
                done_inst = sum(1 for il, rows in inst_rows.items()
                                if len(rows) >= expected_per_inst)
                print(f"    [{dc:>6}/{nr}] {dc*100/nr:5.1f}%  "
                      f"{rate:.1f}/s  ETA={_fmt_time(eta)}  "
                      f"inst={done_inst}/{n_inst_todo}  ok={n_ok}")

    for ilabel, rows in inst_rows.items():
        idir = _inst_dir(ilabel)
        os.makedirs(idir, exist_ok=True)
        csv_path = os.path.join(idir, csv_filename)
        rows.sort(key=lambda r: (r.get('makespan', 1e9) if r.get('valid') else 1e9))
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=SW_COLUMNS, extrasaction='ignore')
            w.writeheader()
            for row in rows:
                w.writerow(row)

    print(f"\n  {phase_name} done in {_fmt_time(time.time() - ts)}")
    print(f"  Valid: {n_ok}/{nr}  |  Instances written: {len(inst_rows)}")


# ═══════════════════════════════════════════════════════════════
# SW TOURNAMENT PHASES
# ═══════════════════════════════════════════════════════════════

def run_phase1(instances, bounds, nw, resume=False):
    pipelines = [(s2, s3) for s2 in STAGE2_METHODS for s3 in STAGE3_METHODS]
    work_items = []
    for n, g, tname, ilabel in instances:
        os.makedirs(_inst_dir(ilabel), exist_ok=True)
        for s2, s3 in pipelines:
            work_items.append((s2, s3, '', n, g, tname, ilabel))
    _run_sw_phase('Phase 1 SW Eval', work_items, instances, bounds, nw,
                  'sw_results.csv', len(pipelines), resume)


def enumerate_s4_configs():
    ids = list(STAGE4_METHODS.keys())
    real = [x for x in ids if x != '4a']
    configs = list(ids)
    for a in real:
        for b in real:
            if a != b:
                configs.append(f"{a}+{b}")
    return configs


def run_phase2(unique_pairs, instances, bounds, nw, resume=False):
    s4_configs = enumerate_s4_configs()
    pairs = sorted(unique_pairs)
    n_pipes = len(pairs) * len(s4_configs)
    
    work_items = []
    for n, g, tname, ilabel in instances:
        os.makedirs(_inst_dir(ilabel), exist_ok=True)
        for s2, s3 in pairs:
            for s4 in s4_configs:
                work_items.append((s2, s3, s4, n, g, tname, ilabel))

    _run_sw_phase('Phase 2 SW Refinement', work_items, instances, bounds, nw,
                  's4_results.csv', n_pipes, resume)


def select_winners(instances, csv_filename, n_tiers=3, max_per=15):
    per_inst = {}
    unique_pairs = set()

    for _, _, _, ilabel in instances:
        csv_path = os.path.join(_inst_dir(ilabel), csv_filename)
        if not os.path.exists(csv_path): continue

        rows = []
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    valid = r.get('valid', '') in ('True', 'true', '1', True)
                    ms = float(r.get('makespan', -1))
                    if valid and ms > 0:
                        s4 = r.get('s4', '')
                        rows.append((ms, r['s2'], r['s3'], s4, r))
                except (ValueError, KeyError):
                    continue

        if not rows: continue

        rows.sort()
        unique_ms = sorted(set(ms for ms, _, _, _, _ in rows))
        threshold = unique_ms[min(n_tiers - 1, len(unique_ms) - 1)]
        selected = [(s2, s3, s4, ms, r)
                     for ms, s2, s3, s4, r in rows if ms <= threshold]
        selected = selected[:max_per]
        per_inst[ilabel] = selected
        for s2, s3, _, _, _ in selected:
            unique_pairs.add((s2, s3))

    return per_inst, unique_pairs


# ═══════════════════════════════════════════════════════════════
# PHASE 3: HW SIMULATION WITH TESTBENCH HASHING
# ═══════════════════════════════════════════════════════════════

def _tb_gen_worker(args):
    """Generate TB string + hash for deduplication."""
    s2_id, s3_id, s4_cfg, n, g, tname, ilabel, sim_timeout = args
    alu_op = ALU_FADD; hw = HW

    result = {
        's2': s2_id, 's3': s3_id, 's4': s4_cfg, 'instance': ilabel,
        'sim_timeout': sim_timeout, 'tb_hash': '', 'tb_sv': '',
        'hw_pass': False, 'hw_cycles': -1, 'perf_stall': -1,
        'perf_retired': -1, 'hw_timeout': False,
        'sim_time_s': 0.0, 'hw_error': '', 'unique_hw_sim': False
    }

    _set_eval_deadline(EVAL_TIMEOUT)

    try:
        tree = CBTree(n); topo = build_topology(tname, g)
        ge = min(g, tree.total_nodes)

        _, s2f = STAGE2_METHODS[s2_id]
        asgn = s2f(tree, ge, topo, hw)
        if not _validate_assignment(tree, asgn, ge):
            result['hw_error'] = 'S2_bad'; return result

        _, s3f = STAGE3_METHODS[s3_id]
        mapping = s3f(tree, asgn, ge, topo, hw)

        if s4_cfg and s4_cfg != '4a':
            if '+' in s4_cfg:
                a_id, b_id = s4_cfg.split('+')
                _, af = STAGE4_METHODS[a_id]; _, bf = STAGE4_METHODS[b_id]
                ref = af(tree, asgn, ge, topo, hw)
                if _validate_assignment(tree, ref, ge):
                    ref = bf(tree, ref, ge, topo, hw)
                else:
                    ref = asgn
            else:
                _, s4f = STAGE4_METHODS[s4_cfg]
                ref = s4f(tree, asgn, ge, topo, hw)
            if _validate_assignment(tree, ref, ge):
                asgn = ref
            mapping = s3f(tree, asgn, ge, topo, hw)

        sched = build_schedule(tree, asgn, mapping, ge, topo, hw, alu_op=alu_op)
        progs = generate_instructions(tree, topo, sched, hw, alu_op=alu_op)

        tb_sv = emit_sv_testbench(
            tree, topo, progs,
            assignment=asgn, addr_alloc=sched.addr_alloc,
            schedule=sched, alu_op=alu_op)

        result['tb_sv'] = tb_sv
        result['tb_hash'] = hashlib.sha256(tb_sv.encode()).hexdigest()

    except AlgoTimeout:
        result['hw_error'] = 'compile_timeout'
    except Exception as e:
        result['hw_error'] = str(e)[:200]

    return result


def _vivado_only_worker(args):
    """Run Vivado on pre-written TB file."""
    ilabel, tb_fname, tb_path, n_leaves, n_nodes, sim_timeout = args
    idir = _inst_dir(ilabel)
    module_name = f"tb_sprs_{n_leaves}L_{n_nodes}G"
    work_dir = os.path.join(idir, f"work_{tb_fname}")

    result = {
        'status': 'error', 'pass': False, 'timeout': False,
        'sim_log': '', 'error_msg': '', 'cycles': -1,
        'perf_stall': -1, 'perf_retired': -1, 'sim_time_s': 0.0,
        'ilabel': ilabel, 'tb_fname': tb_fname
    }

    rtl_paths = get_rtl_paths()
    xvlog = os.path.join(VIVADO_BIN, "xvlog" + VIVADO_EXT)
    xelab = os.path.join(VIVADO_BIN, "xelab" + VIVADO_EXT)
    xsim = os.path.join(VIVADO_BIN, "xsim" + VIVADO_EXT)

    if not os.path.exists(xvlog):
        result['error_msg'] = f"Vivado not found at {VIVADO_BIN}"
        return result

    os.makedirs(work_dir, exist_ok=True)
    t_sim = time.time()
    
    try:
        src_files = rtl_paths + [tb_path]
        p1 = subprocess.run([xvlog, "-sv"] + src_files,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=600, cwd=work_dir)
        if p1.returncode != 0:
            err = p1.stderr.decode('utf-8', errors='replace') if isinstance(p1.stderr, bytes) else str(p1.stderr)
            result['error_msg'] = "xvlog: " + err[:500]; return result

        snap = f"sim_{tb_fname}"
        p2 = subprocess.run([xelab, "-timescale", "1ns/1ps", "-debug", "typical",
                             "-top", module_name, "-snapshot", snap],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=600, cwd=work_dir)
        if p2.returncode != 0:
            err = p2.stderr.decode('utf-8', errors='replace') if isinstance(p2.stderr, bytes) else str(p2.stderr)
            result['error_msg'] = "xelab: " + err[:500]; return result

        p3 = subprocess.run([xsim, snap, "-R"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=sim_timeout, cwd=work_dir)
        out = p3.stdout.decode('utf-8', errors='replace') if isinstance(p3.stdout, bytes) else str(p3.stdout)
        err = p3.stderr.decode('utf-8', errors='replace') if isinstance(p3.stderr, bytes) else str(p3.stderr)
        sim_output = out + err; result['sim_log'] = sim_output

        if "[PASS]" in sim_output:
            result['status'] = 'pass'; result['pass'] = True
        elif "TIMEOUT" in sim_output:
            result['status'] = 'sim_timeout'; result['timeout'] = True
        elif "[FAIL]" in sim_output:
            result['status'] = 'fail'
            for line in sim_output.split('\n'):
                if '[FAIL]' in line or '[ERROR]' in line:
                    result['error_msg'] += line.strip() + '; '
        else:
            result['status'] = 'unknown'; result['error_msg'] = sim_output[-500:]

        for pat, key in [('perf_total', 'cycles'), ('perf_stall', 'perf_stall'),
                         ('perf_retired', 'perf_retired')]:
            vals = re.findall(rf'{pat}=(\d+)', sim_output)
            if vals:
                result[key] = max(int(x) for x in vals) if key == 'cycles' else sum(int(x) for x in vals)

    except subprocess.TimeoutExpired:
        result['status'] = 'process_timeout'; result['timeout'] = True
        result['error_msg'] = f"Timed out after {sim_timeout}s"
    except Exception as e:
        result['error_msg'] = str(e)[:200]

    finally:
        result['sim_time_s'] = round(time.time() - t_sim, 2)
        try: shutil.rmtree(work_dir)
        except: pass

    return result


def run_phase3(instances, final_winners, hw_workers, sim_timeout):
    """Phase 3: Fast TB generation + hashed Vivado deduplication."""
    inst_map = {il: (n, g, tn) for n, g, tn, il in instances}
    work_items = []
    
    for ilabel, winner_list in final_winners.items():
        n, g, tname = inst_map[ilabel]
        for s2, s3, s4, ms, _ in winner_list:
            work_items.append((s2, s3, s4, n, g, tname, ilabel, sim_timeout))

    nr = len(work_items)
    if nr == 0:
        print("  No winners to simulate."); return {}

    print(f"  Step 3A: Generating {nr} testbenches for deduplication...")
    tb_results = []
    with multiprocessing.Pool(processes=hw_workers, initializer=_worker_init,
                              initargs=(instances, {})) as pool:
        for res in pool.imap_unordered(_tb_gen_worker, work_items, chunksize=4):
            tb_results.append(res)
            
    print("  Step 3B: Deduplicating and running Vivado...")
    vivado_queue = []
    leader_map = {} # hash -> leader_res
    follower_map = defaultdict(list) # hash -> [follower_res, ...]
    
    # Identify unique testbenches per instance
    inst_hashes = defaultdict(list)
    for res in tb_results:
        h = res.get('tb_hash')
        if not h:
            continue # compilation error occurred
        key = (res['instance'], h)
        if key not in leader_map:
            res['unique_hw_sim'] = True
            leader_map[key] = res
            inst_hashes[res['instance']].append(h)
            
            s4_cfg = res.get('s4', '')
            safe_s4 = (s4_cfg or 'none').replace('+', '_').replace("'", "")
            tb_fname = f"tb_{res['s2']}_{res['s3']}_{safe_s4}"
            res['tb_fname'] = tb_fname
            
            idir = _inst_dir(res['instance'])
            tb_path = os.path.join(idir, f"{tb_fname}.sv")
            with open(tb_path, 'w') as f:
                f.write(res.pop('tb_sv')) # Write to disk, drop from memory
                
            n, g, _ = inst_map[res['instance']]
            vivado_queue.append((res['instance'], tb_fname, tb_path, n, g, sim_timeout))
        else:
            res['unique_hw_sim'] = False
            res.pop('tb_sv', None)
            follower_map[key].append(res)
            
    n_unique = len(vivado_queue)
    if nr > 0:
        print(f"  Unique behaviors found: {n_unique} / {nr} "
              f"({(nr-n_unique)*100.0/nr:.1f}% simulations skipped)")

    hw_results = defaultdict(list)
    ts = time.time(); dc = 0; n_pass = 0
    
    with multiprocessing.Pool(processes=hw_workers) as pool:
        for sim in pool.imap_unordered(_vivado_only_worker, vivado_queue, chunksize=1):
            dc += 1
            ilabel = sim['ilabel']
            tb_fname = sim['tb_fname']
            
            leader_key = None
            for h in inst_hashes[ilabel]:
                if leader_map[(ilabel, h)]['tb_fname'] == tb_fname:
                    leader_key = (ilabel, h)
                    break
            if not leader_key: continue
            
            leader = leader_map[leader_key]
            for dest in [leader] + follower_map[leader_key]:
                dest['hw_pass'] = sim['pass']
                dest['hw_cycles'] = sim.get('cycles', -1)
                dest['perf_stall'] = sim.get('perf_stall', -1)
                dest['perf_retired'] = sim.get('perf_retired', -1)
                dest['hw_timeout'] = sim.get('timeout', False)
                dest['sim_time_s'] = sim.get('sim_time_s', 0.0)
                if not sim['pass'] and sim.get('error_msg'):
                    dest['hw_error'] = sim['error_msg'][:200]
                
            idir = _inst_dir(ilabel)
            log_path = os.path.join(idir, f"sim_{tb_fname.replace('tb_', '')}.log")
            with open(log_path, 'w') as f:
                f.write(sim.get('sim_log', ''))
                
            if leader['hw_pass']: n_pass += 1
                
            step = max(1, n_unique // 20)
            if dc % step == 0 or dc == n_unique:
                elapsed = time.time() - ts
                rate = dc / max(elapsed, 0.01)
                eta = (n_unique - dc) / max(rate, 0.001)
                print(f"    [{dc:>6}/{n_unique}] {dc*100/n_unique:5.1f}%  "
                      f"ETA={_fmt_time(eta)}  pass={n_pass}")
                      
    print(f"\n  Phase 3 Vivado done in {_fmt_time(time.time() - ts)}")
    
    for res in tb_results:
        hw_results[res['instance']].append(res)
        
    return dict(hw_results)


# ═══════════════════════════════════════════════════════════════
# COMBINED REPORTS
# ═══════════════════════════════════════════════════════════════

def generate_reports(instances, final_winners, hw_results, bounds, mode):
    inst_map = {il: (n, g, tn) for n, g, tn, il in instances}
    summary_rows = []

    for _, _, _, ilabel in instances:
        n, g, tname = inst_map[ilabel]
        idir = _inst_dir(ilabel)
        lb = bounds.get(ilabel, {})
        omega = lb.get('omega', 1)
        active = lb.get('active_bound', '?')

        winner_list = final_winners.get(ilabel, [])
        hw_map = {}
        for res in hw_results.get(ilabel, []):
            hw_map[(res['s2'], res['s3'], res.get('s4', ''))] = res

        w_csv = os.path.join(idir, 'winners.csv')
        with open(w_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=WINNER_COLUMNS, extrasaction='ignore')
            w.writeheader()
            for rank, (s2, s3, s4, ms, sw) in enumerate(winner_list, 1):
                hw = hw_map.get((s2, s3, s4), {})
                pipe = f"{s2}|{s3}" if not s4 else f"{s2}|{s3}|{s4}"
                row = {
                    'rank': rank, 'pipeline': pipe, 's2': s2, 's3': s3, 's4': s4,
                    'makespan': ms,
                    'makespan_sched': sw.get('makespan_sched', ''),
                    'cp_comm': sw.get('cp_comm', ''),
                    'max_load': sw.get('max_load', ''),
                    'edge_cut': sw.get('edge_cut', ''),
                    'load_imbalance': sw.get('load_imbalance', ''),
                    'connected': sw.get('connected', ''),
                    'max_imem': sw.get('max_imem', ''),
                    'imem_ok': sw.get('imem_ok', ''),
                    'omega': omega,
                    'ratio_to_omega': sw.get('ratio_to_omega', ''),
                    'asgn_hash': sw.get('asgn_hash', ''),
                    'tb_hash': hw.get('tb_hash', ''),
                    'hw_pass': hw.get('hw_pass', ''),
                    'hw_cycles': hw.get('hw_cycles', ''),
                    'perf_stall': hw.get('perf_stall', ''),
                    'perf_retired': hw.get('perf_retired', ''),
                    'hw_timeout': hw.get('hw_timeout', ''),
                    'sim_time_s': hw.get('sim_time_s', ''),
                    'hw_error': hw.get('hw_error', ''),
                    'unique_hw_sim': hw.get('unique_hw_sim', '')
                }
                w.writerow(row)

        sw_csv_name = 'sw_results.csv' if mode == 'phase1' else 's4_results.csv'
        n_sw_valid = _count_valid(os.path.join(idir, sw_csv_name))

        best_ms = winner_list[0][3] if winner_list else -1
        s2b, s3b, s4b = (winner_list[0][0], winner_list[0][1],
                          winner_list[0][2]) if winner_list else ('', '', '')
        best_pipe = f"{s2b}|{s3b}" if not s4b else f"{s2b}|{s3b}|{s4b}"
        best_ratio = round(best_ms / omega, 4) if (omega > 0 and best_ms > 0) else -1
        
        n_hw_pass = sum(1 for r in hw_results.get(ilabel, []) if r.get('unique_hw_sim') and r.get('hw_pass'))
        n_unique_sims = sum(1 for r in hw_results.get(ilabel, []) if r.get('unique_hw_sim'))
        
        best_hw = -1
        for r in hw_results.get(ilabel, []):
            if r.get('hw_pass') and r.get('hw_cycles', -1) > 0:
                if best_hw < 0 or r['hw_cycles'] < best_hw:
                    best_hw = r['hw_cycles']

        sw_time = _sum_time(os.path.join(idir, 'sw_results.csv'))
        if mode == 'phase2':
            sw_time += _sum_time(os.path.join(idir, 's4_results.csv'))
        # Only sum sim times for unique hardware sims
        hw_time = sum(r.get('sim_time_s', 0) for r in hw_results.get(ilabel, []) if r.get('unique_hw_sim'))

        summary_rows.append({
            'instance': ilabel, 'N': n, 'G': g, 'topology': tname,
            'omega': omega, 'active_bound': active,
            'best_pipeline': best_pipe, 'best_makespan': best_ms,
            'best_ratio': best_ratio, 'n_sw_valid': n_sw_valid,
            'n_winners': len(winner_list), 'n_unique_sims': n_unique_sims,
            'n_hw_pass': n_hw_pass, 'best_hw_cycles': best_hw,
            'sw_time_s': round(sw_time, 2), 'hw_time_s': round(hw_time, 2)
        })

    summary_csv = os.path.join(RESULTS_DIR, 'summary.csv')
    with open(summary_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)
    return summary_rows


def _count_valid(csv_path):
    if not os.path.exists(csv_path): return 0
    try:
        with open(csv_path) as f:
            return sum(1 for r in csv.DictReader(f)
                       if r.get('valid', '') in ('True', 'true', '1'))
    except:
        return 0


def _sum_time(csv_path):
    if not os.path.exists(csv_path): return 0
    try:
        with open(csv_path) as f:
            return sum(float(r.get('time_s', 0)) for r in csv.DictReader(f))
    except:
        return 0


def _print_summary(instances, bounds, winners, hw_results=None):
    if hw_results is None: hw_results = {}
    print(f'\n{"="*80}')
    print(f'  RESULTS')
    print(f'{"="*80}')
    print(f'  {"Instance":24s}  {"Best Pipeline":24s}  {"MS":>6}  {"Om":>6}  '
          f'{"Ratio":>6}  {"HW":>3}')
    print(f'  {"-"*78}')
    for _, _, _, ilabel in instances:
        wl = winners.get(ilabel, [])
        lb = bounds.get(ilabel, {})
        omega = lb.get('omega', 1)
        if wl:
            s2, s3, s4, ms, _ = wl[0]
            pipe = f"{s2}|{s3}" if not s4 else f"{s2}|{s3}|{s4}"
            ratio = f"{ms/omega:.2f}" if omega > 0 and ms > 0 else 'N/A'
            n_hw = sum(1 for r in hw_results.get(ilabel, []) if r.get('unique_hw_sim') and r.get('hw_pass'))
            hw_str = str(n_hw) if n_hw > 0 else '-'
        else:
            pipe = '-'; ms = -1; ratio = 'N/A'; hw_str = '-'
        print(f"  {ilabel:24s}  {pipe:24s}  {ms:>6.0f}  {omega:>6.0f}  "
              f"{ratio:>6}  {hw_str:>3}")

    print(f'\n  Output: {RESULTS_DIR}/')
    print(f'  Summary: {os.path.join(RESULTS_DIR, "summary.csv")}')
    for _, _, _, ilabel in instances[:3]:
        idir = _inst_dir(ilabel)
        files = sorted(os.listdir(idir)) if os.path.exists(idir) else []
        print(f'  {ilabel}/: {", ".join(files)}')
    if len(instances) > 3:
        print(f'  ... +{len(instances)-3} more')
    print(f'{"="*80}\n')


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='SPRS Tournament v8.0')
    parser.add_argument('--mode', choices=['phase1', 'phase2'], required=True,
                        help='Choose tournament mode (both feature HW sim)')
    parser.add_argument('--workers', type=int, default=DEFAULT_SW_WORKERS,
                        help=f'SW workers (default: {DEFAULT_SW_WORKERS})')
    parser.add_argument('--hw-workers', type=int, default=DEFAULT_HW_WORKERS,
                        help=f'HW sim workers (default: {DEFAULT_HW_WORKERS})')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip-hw', action='store_true',
                        help='Skip Phase 3 (Vivado HW Sim)')
    parser.add_argument('--n-tiers', type=int, default=3)
    parser.add_argument('--max-per-instance', type=int, default=15)
    parser.add_argument('--sim-timeout', type=int, default=SIM_TIMEOUT)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-instance', type=str, default='small_dense_hc')
    args = parser.parse_args()

    nw = args.workers
    instances = list(TEST_INSTANCES)
    n_inst = len(instances)

    if args.smoke:
        smoke = None
        for inst in instances:
            if inst[3] == args.smoke_instance:
                smoke = inst; break
        if not smoke:
            print(f"ERROR: '{args.smoke_instance}' not found")
            return
        instances = [smoke]; n_inst = 1

    p1_pipes = [(s2, s3) for s2 in STAGE2_METHODS for s3 in STAGE3_METHODS]
    s4_cfgs = enumerate_s4_configs()

    print('=' * 80)
    print(f'  SPRS Tournament v8.0 — Mode: {args.mode.upper()}')
    print('=' * 80)
    print(f'  Instances:   {n_inst}')
    
    if args.mode == 'phase1':
        print(f'  Phase 1:     {len(p1_pipes)} S2xS3 x {n_inst} inst = '
              f'{len(p1_pipes)*n_inst} items')
    elif args.mode == 'phase2':
        print(f'  Phase 1:     (Required for pre-computation) {len(p1_pipes)*n_inst} items')
        print(f'  Phase 2:     P1 winners x {len(s4_cfgs)} S4 configs x {n_inst} inst')
        
    if not args.skip_hw:
        print(f'  Phase 3:     Deduplicated HW sim for final winners '
              f'(workers: {args.hw_workers})')
    else:
        print(f'  Phase 3:     SKIPPED (--skip-hw)')
        
    print(f'  Eval timeout: {EVAL_TIMEOUT}s  |  Sim timeout: {SIM_TIMEOUT}s')
    print(f'  Winner tiers: {args.n_tiers} (Max {args.max_per_instance})  |  ALU: FADD')
    print(f'  Output:      {RESULTS_DIR}/')
    print()

    if args.dry_run:
        print('  DRY RUN\n')
        return

    # Precompute
    print('  Precomputing...')
    t0 = time.time()
    precompute_all_instances(instances)
    print(f'  Done in {time.time()-t0:.1f}s')
    bounds = compute_and_save_bounds(instances)
    print(f'  Lower bounds: {len(bounds)} instances\n')

    # ── PHASE 1 ──────────────────────────────────────────────
    print('-' * 80)
    print('  PHASE 1: 180 S2 x S3 (no refinement)')
    print('-' * 80)
    run_phase1(instances, bounds, nw, resume=args.resume)

    print('\n' + '-' * 80)
    print(f'  PHASE 1 WINNERS (tiers={args.n_tiers})')
    print('-' * 80)
    p1_winners, p1_unique = select_winners(
        instances, 'sw_results.csv',
        n_tiers=args.n_tiers, max_per=args.max_per_instance)

    total_p1w = sum(len(w) for w in p1_winners.values())
    print(f'  Total P1 winners: {total_p1w} across {len(p1_winners)} instances')
    print(f'  Unique (S2,S3) pairs: {len(p1_unique)}')

    if args.mode == 'phase1':
        final_winners = p1_winners
    elif args.mode == 'phase2':
        # ── PHASE 2 ──────────────────────────────────────────────
        print('\n' + '-' * 80)
        print('  PHASE 2: Winner pairs x S4 refinement')
        print('-' * 80)
        run_phase2(p1_unique, instances, bounds, nw, resume=args.resume)

        print('\n' + '-' * 80)
        print(f'  PHASE 2 WINNERS (tiers={args.n_tiers})')
        print('-' * 80)
        p2_winners, _ = select_winners(
            instances, 's4_results.csv',
            n_tiers=args.n_tiers, max_per=args.max_per_instance)

        total_p2w = sum(len(w) for w in p2_winners.values())
        print(f'  Total P2 winners: {total_p2w} across {len(p2_winners)} instances')
        final_winners = p2_winners

    if args.skip_hw:
        generate_reports(instances, final_winners, {}, bounds, mode=args.mode)
        _print_summary(instances, bounds, final_winners)
        return

    # ── PHASE 3 ─────────────────────────────────────────────
    print('\n' + '-' * 80)
    print('  PHASE 3: Vivado HW Simulation (Deduplicated)')
    print('-' * 80)
    hw_results = run_phase3(instances, final_winners, args.hw_workers,
                            args.sim_timeout)

    # ── REPORTS ──────────────────────────────────────────────
    print('\n' + '-' * 80)
    print('  GENERATING REPORTS')
    print('-' * 80)
    generate_reports(instances, final_winners, hw_results, bounds, mode=args.mode)
    _print_summary(instances, bounds, final_winners, hw_results)


if __name__ == '__main__':
    main()
