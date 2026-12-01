#!/usr/bin/env python3
"""Stage 2 experiments: chance-constrained RRT (CC-RRT) on the FR3.

Follows Luders, Kothari & How, "Chance Constrained RRT for Probabilistic Robustness to
Environmental Uncertainty" (AIAA GNC 2010), Sec. VI, on the 7-DoF FR3 with a tracking-error
model identified from the simulated FR3's tracking logs (docs/media/fr3_trajectories/logs).

    python3 docs/media/stage2_ccrrt/run_stage2.py
    python3 docs/media/stage2_ccrrt/run_stage2.py --only E3 --trials 3

Experiments
  E1  noise model: leave-one-log-out check of e_{t+1} = A e_t + c + w        (ours)
  E2  erf risk bound (eqs. 38-40) vs Monte Carlo, linearised and with real FK  (ours)
  E3  Table 1: simple scene, Nominal / Offline 0.5 / Online 0.5, 0.9, 0.99    (paper VI-A)
  E4  Table 2: cluttered scene (5x the boxes), same rows, time-per-node scaling (paper VI-B)
  E5  uncertain obstacles: one box with large P_c, the rest P_c/200          (paper VI-C)
  E6  goal configuration chosen on the Stage 1 self-motion manifold          (ours)

E3/E4 run two uncertainty settings: 'process' (the FR3's measured tracking noise only, as in
the paper's Tables 1-2) and 'perception' (process noise plus a 1 cm obstacle position
uncertainty on every box). Results are merged into results.json, so --only keeps the rest.
"""

import argparse
import csv
import datetime
import glob
import json
import multiprocessing as mp
import os
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

from arm_redundancy.sampler import traverse  # noqa: E402
from arm_redundancy.baseline import random_ik_samples  # noqa: E402
from arm_redundancy.task import FR3PoseTask  # noqa: E402
from arm_robust.cc_rrt import plan, steer  # noqa: E402
from arm_robust.collision_model import link_spheres, sphere_world  # noqa: E402
from arm_robust.montecarlo import in_collision, mc_collision_rate, sphere_centres  # noqa: E402
from arm_robust.noise_model import (fit_error, fit_error_model, load_logs,  # noqa: E402
                                    propogate, steady_state)
from arm_robust.risk import config_risk  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
LOG_DIR = os.path.join(REPO, 'docs', 'media', 'fr3_trajectories', 'logs')

Q_START = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])   # FR3 ready pose
Q_GOAL = Q_START + np.array([1.8, 0, 0, 0, 0, 0, 0])            # base swings 103 deg
PLAN_KW = dict(max_step=0.2, v_max=0.5, goal_bias=0.1, tol=0.05, n_near=5)
ITERS = 2000
N_SIMPLE, N_CLUTTER = 4, 20           # paper: 4 and 20 obstacles
BOX_SIZE = (0.04, 0.10)               # box edge range [m]
BOX_CLEAR = 0.03                      # min clearance of every box to start/goal arm [m]
SIGMA_PERCEPTION = 0.01               # obstacle position std for the 'perception' setting [m]
SIGMA_A = 0.015                       # E5: std of the uncertain box [m]; others SIGMA_A/sqrt(200)
N_MC = 200                            # Monte Carlo executions per planned path
ROWS = [('Nominal RRT', 'nominal', None), ('Offline CC-RRT', 'offline', 0.5),
        ('Online CC-RRT', 'online', 0.5), ('Online CC-RRT', 'online', 0.9),
        ('Online CC-RRT', 'online', 0.99)]

# Palette (validated): grey reference, orange slot 2, blue ordinal ramp for p_safe.
C_NOM, C_OFF = '#9a9a9a', '#f47230'
C_ON = {0.5: '#84b9f3', 0.9: '#338ced', 0.99: '#1757ac'}
C_LIN, C_FK = '#257de0', '#f47230'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
JOINT_COLORS = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#2370cd', '#1757ac', '#f47230']


# ----------------------------------------------------------------------------- helpers

def summarize(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {'median': None, 'q25': None, 'q75': None, 'mean': None, 'count': 0}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {'median': float(med), 'q25': float(q25), 'q75': float(q75),
            'mean': float(v.mean()), 'count': int(v.size)}


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.6g' % r[k] if isinstance(r.get(k), float) else r.get(k))
                        for k in fields})


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=HERE, text=True).strip()
    except Exception:
        return None


def style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def row_label(name, p_safe):
    return name if p_safe is None else '%s %.2g' % (name, p_safe)


def row_color(mode, p_safe):
    return C_NOM if mode == 'nominal' else C_OFF if mode == 'offline' else C_ON[p_safe]


def save(fig, out, name):
    fig.savefig(os.path.join(out, 'figures', name), dpi=150, bbox_inches='tight')
    plt.close(fig)


class Ctx:
    """Shared model: task, sphere model (link0 dropped: it is fixed), noise model."""

    def __init__(self):
        self.task = FR3PoseTask()
        self.spheres = [s for s in link_spheres() if s[0] != 'fr3_link0']
        self.radii = np.concatenate([s[2] for s in self.spheres])
        self.logs = load_logs(sorted(glob.glob(os.path.join(LOG_DIR, '*.csv'))))
        self.A, self.c, self.P_w, self.dt = fit_error_model(self.logs)
        self.m_inf, self.P_inf = steady_state(self.A, self.c, self.P_w)


_CTX = [None]
_JOBS = [1]


def pmap(fn, jobs):
    """Run fn over jobs in forked workers that share the global Ctx (Linux fork)."""
    if _JOBS[0] <= 1:
        return [fn(j) for j in jobs]
    with mp.get_context('fork').Pool(_JOBS[0]) as pool:
        return pool.map(fn, jobs, chunksize=1)


def clearance(ctx, q, boxes):
    """Smallest clearance of any sphere to any box [m], negative = collision.

    Uses the planner's own collision model (the box grown by r on every axis, as in box_risk
    and in_collision): the clearance of one pair is how far the centre is outside the grown
    box along its best face.
    """
    p = sphere_centres(ctx.task, ctx.spheres, q)
    r = ctx.radii[:, None]
    d = np.inf
    for b in boxes:
        lo, hi = b[0], b[1]
        gap = np.maximum(lo - r - p, p - hi - r).max(axis=1)
        d = min(d, gap.min())
    return d


def timed_path(ctx, path):
    path = [np.asarray(q, dtype=float) for q in path]
    Q = [steer(path[0], path[1], np.inf, PLAN_KW['v_max'], ctx.dt)]
    for k in range(1, len(path) - 1):
        Q.append(steer(path[k], path[k + 1], np.inf, PLAN_KW['v_max'], ctx.dt)[1:])
    return np.vstack(Q)


def make_scene(ctx, n_block, n_free, rng):
    """Boxes that block the direct swing, plus boxes scattered over the workspace.

    n_block boxes are centred near sphere centres swept by the middle third of the straight
    joint-space path, so the direct path is blocked, as in the paper's scenes. n_free boxes
    are scattered in the arm's workspace (radius 0.25-0.75 m, z 0.1-0.9 m, around the swing).
    Every box keeps BOX_CLEAR from the start and goal arm.
    """
    Q = timed_path(ctx, [Q_START, Q_GOAL])
    n = len(Q)
    pts = np.vstack([sphere_centres(ctx.task, ctx.spheres, q) for q in Q[n // 3:2 * n // 3:3]])
    pts = pts[pts[:, 2] > 0.15]
    boxes = []

    def ok(b):
        return (clearance(ctx, Q_START, [b]) > BOX_CLEAR and
                clearance(ctx, Q_GOAL, [b]) > BOX_CLEAR)

    while len(boxes) < n_block:
        c0 = pts[rng.integers(len(pts))] + rng.normal(0, 0.03, 3)
        h = rng.uniform(*BOX_SIZE, 3) / 2
        if ok((c0 - h, c0 + h)):
            boxes.append((c0 - h, c0 + h))
    while len(boxes) < n_block + n_free:
        rad, ang = rng.uniform(0.25, 0.75), rng.uniform(-0.6, Q_GOAL[0] + 0.6)
        c0 = np.array([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.1, 0.9)])
        h = rng.uniform(*BOX_SIZE, 3) / 2
        if ok((c0 - h, c0 + h)):
            boxes.append((c0 - h, c0 + h))
    return boxes


def with_cov(boxes, P_c):
    return [(b[0], b[1], P_c) for b in boxes]


# ----------------------------------------------------------------------------- E1

def run_e1(ctx):
    """Leave-one-log-out: fit on four logs, test on the fifth.

    Reports, per joint, the fraction of held-out one-step residuals inside +-2 sqrt(P_w)
    and of held-out errors inside m_inf +- 2 sqrt(P_inf). A Gaussian gives 95.4%.
    """
    names = [os.path.splitext(os.path.basename(p))[0]
             for p in sorted(glob.glob(os.path.join(LOG_DIR, '*.csv')))]
    rows = []
    for k, name in enumerate(names):
        train = [lg for i, lg in enumerate(ctx.logs) if i != k]
        A, c, P_w, _ = fit_error_model(train)
        m_inf, P_inf = steady_state(A, c, P_w)
        t, q_des, q_meas = ctx.logs[k]
        e = q_meas - q_des
        res = e[1:] - (e[:-1] @ A.T + c)
        in_step = np.abs(res) <= 2 * np.sqrt(np.diag(P_w))
        in_ss = np.abs(e - m_inf) <= 2 * np.sqrt(np.diag(P_inf))
        for j in range(7):
            rows.append({'held_out': name, 'joint': j + 1, 'a': float(A[j, j]),
                         'step_within_2sigma': float(in_step[:, j].mean()),
                         'steady_within_2sigma': float(in_ss[:, j].mean())})
    mean, cov = fit_error(ctx.logs)
    table = []
    for j in range(7):
        r = [x for x in rows if x['joint'] == j + 1]
        table.append({'joint': j + 1, 'a': float(ctx.A[j, j]),
                      'noise_std_mrad': 1e3 * float(np.sqrt(ctx.P_w[j, j])),
                      'steady_std_mrad': 1e3 * float(np.sqrt(ctx.P_inf[j, j])),
                      'steady_mean_mrad': 1e3 * float(ctx.m_inf[j]),
                      'measured_std_mrad': 1e3 * float(np.sqrt(cov[j, j])),
                      'heldout_step_within_2sigma': float(np.mean([x['step_within_2sigma'] for x in r])),
                      'heldout_steady_within_2sigma': float(np.mean([x['steady_within_2sigma'] for x in r]))})
    return rows, table


def fig_e1(ctx, table, out):
    n = 3000
    _, P = propogate(ctx.A, ctx.c, ctx.P_w, np.zeros(7), np.zeros((7, 7)), n)
    tt = np.arange(n + 1) * ctx.dt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for j in range(7):
        ax = axes[1] if j == 6 else axes[0]
        ax.plot(tt, 1e3 * np.sqrt(P[:, j, j]), color=JOINT_COLORS[j], lw=2, label='joint %d' % (j + 1))
        ax.axhline(table[j]['measured_std_mrad'], color=JOINT_COLORS[j], lw=1, ls='--')
    axes[0].set_title('Joints 1-6: std from a known start', fontsize=10)
    axes[1].set_title('Joint 7 (friction dead band)', fontsize=10)
    for ax in axes:
        ax.set_xlabel('time since last measurement [s]')
        ax.set_ylabel('tracking-error std [mrad]')
        style_axes(ax)
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    axes[1].legend(fontsize=7, frameon=False)
    fig.text(0.5, -0.04, 'dashed: measured std over all five logs', ha='center', fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, 'fig_e1_noise_growth.png')


# ----------------------------------------------------------------------------- E2

def run_e2(ctx, rng, n_mc=50000):
    """Bound vs Monte Carlo for single (sphere, box) pairs at controlled gaps.

    For random configurations and spheres, a box is put on one side of the sphere at a gap of
    z standard deviations along that axis ('face'), or diagonally so two faces matter
    ('corner'). The bound (eq. 39-40) is compared with Monte Carlo sampling the sphere
    position from N(p, J P J^T) ('linearised') and sampling the joint error through FK.
    """
    rows = []
    zs = [-1.0, 0.0, 1.0, 2.0, 3.0, 3.5]
    task = ctx.task
    q_mean_list = [task.random_q(rng) for _ in range(6)]
    for qi, q in enumerate(q_mean_list):
        qm = q + ctx.m_inf
        si = int(rng.integers(len(ctx.spheres)))
        name, C, r = ctx.spheres[si]
        k = int(rng.integers(len(r)))
        S1 = [(name, C[k:k + 1], r[k:k + 1])]
        p, rad, J = sphere_world(task, S1, qm)
        p, rad, J = p[0], rad[0], J[0]
        Sig = J @ ctx.P_inf @ J.T
        sd = np.sqrt(np.diag(Sig))
        ax = int(np.argmax(sd))
        other = (ax + 1) % 3
        for kind in ('face', 'corner'):
            for z in zs:
                lo = p - 1.0
                hi = p + 1.0
                lo[ax] = p[ax] + rad + z * sd[ax]
                hi[ax] = lo[ax] + 0.3
                if kind == 'corner':
                    lo[other] = p[other] + rad + z * sd[other]
                    hi[other] = lo[other] + 0.3
                box = (lo, hi)
                bound = config_risk(task, S1, qm, ctx.P_inf, [box])
                X = rng.multivariate_normal(p, Sig, n_mc)
                lin = np.all((X > lo - rad) & (X < hi + rad), axis=1).mean()
                E = rng.multivariate_normal(ctx.m_inf, ctx.P_inf, n_mc)
                hits = 0
                for e in E:
                    hits += in_collision(sphere_centres(task, S1, q + e), np.array([rad]), [box])
                rows.append({'config': qi, 'sphere': '%s[%d]' % (name, k), 'kind': kind, 'z': z,
                             'axis': 'xyz'[ax], 'sigma_mm': 1e3 * float(sd[ax]), 'bound': float(bound),
                             'mc_linearised': float(lin), 'mc_fk': float(hits / n_mc), 'n_mc': n_mc})
    return rows


def fig_e2(rows, out):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    floor = 1e-5
    for kind, mk in (('face', 'o'), ('corner', 's')):
        r = [x for x in rows if x['kind'] == kind]
        b = np.array([x['bound'] for x in r])
        for key, col, lab in (('mc_linearised', C_LIN, 'linearised'), ('mc_fk', C_FK, 'real FK')):
            m = np.maximum([x[key] for x in r], floor)
            ax.scatter(np.maximum(b, floor), m, s=36, marker=mk, color=col, edgecolor='white',
                       linewidth=1, label='%s, %s' % (lab, kind), zorder=3)
    ax.plot([floor, 1], [floor, 1], color=AXIS, lw=1.5, zorder=1)
    ax.text(2e-5, 6e-5, 'measured = bound', color=INK2, fontsize=8, rotation=38)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('risk bound Delta (eqs. 39-40)')
    ax.set_ylabel('Monte Carlo collision rate')
    ax.set_title('Bound vs measured collision rate', fontsize=10)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    fig.text(0.5, -0.03, 'points below the line: the bound holds; zero rates drawn at 1e-5',
             ha='center', fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, 'fig_e2_bound_vs_mc.png')


# ----------------------------------------------------------------------------- E3 / E4

def _table_trial(job):
    ctx = _CTX[0]
    boxes, setting, seed, ri, trial, n_mc = job
    name, mode, p_safe = ROWS[ri]
    P_c = SIGMA_PERCEPTION ** 2 * np.eye(3) if setting == 'perception' else None
    rng = np.random.default_rng([seed, ri, trial])
    if mode == 'nominal':
        path, info = plan(ctx.task, ctx.spheres, Q_START, Q_GOAL, ctx.A, ctx.c, 0 * ctx.P_w,
                          ctx.dt, boxes, None, p_safe=0.5, iters=ITERS, rng=rng, **PLAN_KW)
    else:
        path, info = plan(ctx.task, ctx.spheres, Q_START, Q_GOAL, ctx.A, ctx.c, ctx.P_w, ctx.dt,
                          with_cov(boxes, P_c), None, p_safe=p_safe, iters=ITERS, rng=rng,
                          mode=mode, **PLAN_KW)
    row = {'row': row_label(name, p_safe), 'mode': mode, 'p_safe': p_safe,
           'setting': setting, 'trial': trial, 'found': bool(info['ok']),
           'nodes': info['nodes'], 'rejected': info['rejected'],
           'time_per_node_ms': 1e3 * info['time_s'] / info['nodes'],
           'plan_time_s': info['time_s']}
    if info['ok']:
        Q = timed_path(ctx, path)
        row['path_duration_s'] = (len(Q) - 1) * ctx.dt
        row['min_clearance_mm'] = 1e3 * min(clearance(ctx, q, boxes) for q in Q[::2])
        mc = mc_collision_rate(ctx.task, ctx.spheres, path, ctx.A, ctx.c, ctx.P_w, ctx.dt,
                               boxes, n_mc, np.random.default_rng([seed, ri, trial, 1]), P_c=P_c)
        once = mc_collision_rate(ctx.task, ctx.spheres, path, ctx.A, ctx.c, ctx.P_w, ctx.dt,
                                 boxes, 1, np.random.default_rng([seed, ri, trial, 2]), P_c=P_c)
        row['mc_collision_rate'] = float(mc['p_path'])
        row['executed_safe'] = bool(once['p_path'] == 0)
        row['path'] = [list(map(float, q)) for q in path]
    print('  %-22s %-10s trial %d found=%s %s' % (
        row['row'], setting, trial, row['found'],
        '' if not row['found'] else 'dur %.1fs mc %.2f' % (
            row['path_duration_s'], row['mc_collision_rate'])), flush=True)
    return row


def run_trials(ctx, boxes, setting, n_trials, seed, n_mc=N_MC):
    """One table: every row of ROWS, n_trials planner seeds each (trials run in parallel)."""
    jobs = [(boxes, setting, seed, ri, trial, n_mc)
            for ri in range(len(ROWS)) for trial in range(n_trials)]
    return pmap(_table_trial, jobs)


def aggregate_trials(rows):
    table = []
    for name, mode, p_safe in ROWS:
        lab = row_label(name, p_safe)
        r = [x for x in rows if x['row'] == lab]
        f = [x for x in r if x['found']]
        table.append({'row': lab, 'mode': mode, 'p_safe': p_safe, 'trials': len(r),
                      'time_per_node_ms': summarize([x['time_per_node_ms'] for x in r])['mean'],
                      'path_found': len(f),
                      'path_duration_s': summarize([x['path_duration_s'] for x in f])['mean'],
                      'safe_to_goal': sum(x['executed_safe'] for x in f),
                      'mc_collision_rate': summarize([x['mc_collision_rate'] for x in f])['mean'],
                      'min_clearance_mm': summarize([x['min_clearance_mm'] for x in f])['median'],
                      'rejected': summarize([x['rejected'] for x in r])['mean']})
    return table


def fig_table(tables, title, out, name):
    """Path duration and Monte Carlo collision rate per row, for each uncertainty setting."""
    settings = list(tables.keys())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = [row_label(n, p) for n, _, p in ROWS]
    x = np.arange(len(ROWS))
    width = 0.38
    for si, setting in enumerate(settings):
        t = tables[setting]
        off = (si - (len(settings) - 1) / 2) * (width + 0.02)
        for k, (nm, mode, p) in enumerate(ROWS):
            col = row_color(mode, p)
            hatch = None if setting == 'process' else '////'
            dur = t[k]['path_duration_s'] or 0
            mc = t[k]['mc_collision_rate'] or 0
            axes[0].bar(x[k] + off, dur, width, color=col, edgecolor='white', linewidth=2,
                        hatch=hatch)
            axes[1].bar(x[k] + off, mc, width, color=col, edgecolor='white', linewidth=2,
                        hatch=hatch)
    axes[0].set_ylabel('path duration [s]')
    axes[1].set_ylabel('Monte Carlo collision rate per path')
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=7)
        style_axes(ax)
    axes[0].set_title('Path duration (initial path)', fontsize=10)
    axes[1].set_title('Executed paths that collide', fontsize=10)
    if len(settings) > 1:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(facecolor='#c2c2c2', edgecolor='white', label='process noise only'),
                            Patch(facecolor='#c2c2c2', edgecolor='white', hatch='////',
                                  label='process + 1 cm obstacle uncertainty')],
                   fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.0),
                   ncol=2)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, out, name)


# ----------------------------------------------------------------------------- E5

def e5_boxes(boxes):
    """Box 0 carries P_a = SIGMA_A^2 I and the rest P_a/200 (paper VI-C). Boxes are reordered
    so the uncertain one is the one that keeps the start and goal risk lowest: the paper's
    uncertain obstacle is not next to the start, so the root itself stays feasible."""
    ctx = _CTX[0]
    P_a = SIGMA_A ** 2 * np.eye(3)
    best, best_risk = 0, np.inf
    for i0 in range(len(boxes)):
        unc = [(b[0], b[1], P_a if i == i0 else P_a / 200) for i, b in enumerate(boxes)]
        rk = max(config_risk(ctx.task, ctx.spheres, q + ctx.m_inf, ctx.P_inf / 100, unc)
                 for q in (Q_START, Q_GOAL))
        if rk < best_risk:
            best, best_risk = i0, rk
    order = [best] + [i for i in range(len(boxes)) if i != best]
    return [(boxes[i][0], boxes[i][1], P_a if k == 0 else P_a / 200) for k, i in enumerate(order)]


def _e5_trial(job):
    ctx = _CTX[0]
    boxes, setting, trial, seed, n_mc = job
    P_w = ctx.P_w / 100
    unc = e5_boxes(boxes)
    pb = unc if setting == 'uncertain obstacles' else boxes
    path, info = plan(ctx.task, ctx.spheres, Q_START, Q_GOAL, ctx.A, ctx.c, P_w, ctx.dt, pb,
                      None, p_safe=0.99, iters=ITERS, rng=np.random.default_rng([seed, 5, trial]),
                      **PLAN_KW)
    row = {'setting': setting, 'trial': trial, 'found': bool(info['ok']),
           'nodes': info['nodes'], 'rejected': info['rejected']}
    if info['ok']:
        Q = timed_path(ctx, path)
        cl = [1e3 * min(clearance(ctx, q, [b]) for q in Q[::2]) for b in unc]
        row['clearance_uncertain_box_mm'] = cl[0]
        row['clearance_other_boxes_mm'] = min(cl[1:])
        row['path_duration_s'] = (len(Q) - 1) * ctx.dt
        mc = mc_collision_rate(ctx.task, ctx.spheres, path, ctx.A, ctx.c, P_w, ctx.dt, unc, n_mc,
                               np.random.default_rng([seed, 5, trial, 1]))
        row['mc_collision_rate'] = float(mc['p_path'])
        row['path'] = [list(map(float, q)) for q in path]
    print('  E5 %-20s trial %d found=%s' % (setting, trial, row['found']), flush=True)
    return row


def run_e5(ctx, boxes, n_trials, seed, n_mc=N_MC):
    """See _e5_trial; returns the trial rows, the table and the reordered boxes."""
    return _run_e5(ctx, boxes, n_trials, seed, n_mc), e5_boxes(boxes)


def _run_e5(ctx, boxes, n_trials, seed, n_mc=N_MC):
    """Sec. VI-C: P_w/100, box 0 with P_a = SIGMA_A^2 I, the rest P_a/200; Online 0.99.

    The 'process only' setting plans with no obstacle uncertainty; both are executed in Monte
    Carlo against the uncertain obstacles.
    """
    jobs = [(boxes, setting, trial, seed, n_mc)
            for setting in ('uncertain obstacles', 'process only') for trial in range(n_trials)]
    rows = pmap(_e5_trial, jobs)
    table = []
    for setting in ('uncertain obstacles', 'process only'):
        f = [x for x in rows if x['setting'] == setting and x['found']]
        table.append({'setting': setting, 'found': len(f),
                      'trials': len([x for x in rows if x['setting'] == setting]),
                      'clearance_uncertain_box_mm': summarize([x['clearance_uncertain_box_mm'] for x in f])['median'],
                      'clearance_other_boxes_mm': summarize([x['clearance_other_boxes_mm'] for x in f])['median'],
                      'path_duration_s': summarize([x['path_duration_s'] for x in f])['mean'],
                      'mc_collision_rate': summarize([x['mc_collision_rate'] for x in f])['mean']})
    return rows, table


def hand_track(ctx, path):
    Q = timed_path(ctx, path)
    hand = [i for i, s in enumerate(ctx.spheres) if s[0] == 'fr3_hand'][0]
    off = sum(len(s[2]) for s in ctx.spheres[:hand]) + 1
    return np.array([sphere_centres(ctx.task, ctx.spheres, q)[off] for q in Q[::3]])


def mark_ends(ctx, ax):
    hand = [i for i, s in enumerate(ctx.spheres) if s[0] == 'fr3_hand'][0]
    off = sum(len(s[2]) for s in ctx.spheres[:hand]) + 1
    for q, mk, lab in ((Q_START, 'D', 'start'), (Q_GOAL, '*', 'goal')):
        h = sphere_centres(ctx.task, ctx.spheres, q)[off]
        ax.scatter([h[0]], [h[1]], marker=mk, s=110, color=INK, edgecolor='white', linewidth=1.5,
                   zorder=5, label=lab)


def draw_boxes(ax, boxes, colors=None):
    for i, b in enumerate(boxes):
        col = INK2 if colors is None else colors[i]
        ax.add_patch(Rectangle((b[0][0], b[0][1]), b[1][0] - b[0][0], b[1][1] - b[0][1],
                               facecolor='none', edgecolor=col, lw=1.5))


def fig_e5(ctx, rows, boxes, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    draw_boxes(ax, boxes, [C_OFF] + [INK2] * (len(boxes) - 1))
    for setting, col in (('process only', C_NOM), ('uncertain obstacles', C_ON[0.99])):
        for x in rows:
            if x['setting'] == setting and x['found']:
                h = hand_track(ctx, x['path'])
                ax.plot(h[:, 0], h[:, 1], color=col, lw=1.5, alpha=0.8)
        ax.plot([], [], color=col, lw=2, label=setting)
    ax.plot([], [], color=C_OFF, lw=1.5, label='uncertain box (std %.0f mm)' % (1e3 * SIGMA_A))
    mark_ends(ctx, ax)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Hand paths, top view (Online CC-RRT 0.99)', fontsize=10)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, out, 'fig_e5_uncertain_obstacles.png')


def fig_paths(ctx, rows, boxes, setting, out, name):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    draw_boxes(ax, boxes)
    for nm, mode, p in ROWS:
        lab = row_label(nm, p)
        for x in rows:
            if x['row'] == lab and x['setting'] == setting and x['found']:
                h = hand_track(ctx, x['path'])
                ax.plot(h[:, 0], h[:, 1], color=row_color(mode, p), lw=1.5)
                break
        ax.plot([], [], color=row_color(mode, p), lw=2, label=lab)
    mark_ends(ctx, ax)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Hand path of trial 0 per row, top view', fontsize=10)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.text(0.5, -0.02, 'top view: boxes span different heights; the whole arm, not only the hand, '
             'must clear them', ha='center', fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, out, name)


# ----------------------------------------------------------------------------- E6

def _e6_trial(job):
    ctx = _CTX[0]
    task = ctx.task
    gname, qg, scene, seed, trial, n_mc = job
    P_c = SIGMA_PERCEPTION ** 2 * np.eye(3)
    pb = with_cov(scene, P_c)
    g_risk = config_risk(task, ctx.spheres, qg + ctx.m_inf, ctx.P_inf, pb)
    path, inf = plan(task, ctx.spheres, Q_START, qg, ctx.A, ctx.c, ctx.P_w, ctx.dt, pb, None,
                     p_safe=0.99, iters=ITERS, rng=np.random.default_rng([seed, 6, trial]),
                     **PLAN_KW)
    row = {'goal': gname, 'trial': trial, 'goal_risk': float(g_risk),
           'found': bool(inf['ok']), 'nodes': inf['nodes']}
    if inf['ok']:
        Q = timed_path(ctx, path)
        row['path_duration_s'] = (len(Q) - 1) * ctx.dt
        mc = mc_collision_rate(task, ctx.spheres, path, ctx.A, ctx.c, ctx.P_w, ctx.dt, scene,
                               n_mc, np.random.default_rng([seed, 6, trial, 1]), P_c=P_c)
        row['mc_collision_rate'] = float(mc['p_path'])
    print('  E6 %-20s trial %d found=%s' % (gname, trial, row['found']), flush=True)
    return row


def run_e6(ctx, boxes, n_trials, seed, n_mc=N_MC):
    """Pick the goal configuration for the goal pose on the Stage 1 self-motion manifold.

    The goal pose is fk(Q_GOAL). The scene is E3's plus one box 5-15 mm from the goal elbow
    (and >5 cm from the start arm), with 1 cm obstacle uncertainty everywhere. Three goal
    configurations are compared: a limit-aware, collision-free random IK solution (what a
    deterministic pipeline would hand the planner), the lowest-risk manifold sample, and the
    lowest-risk sample among the third of samples nearest the start.
    """
    task = ctx.task
    task.set_target_pose(task.fk(Q_GOAL))
    P_c = SIGMA_PERCEPTION ** 2 * np.eye(3)
    p, r, _ = sphere_world(task, ctx.spheres, Q_GOAL)
    elbow = [i for i, s in enumerate(ctx.spheres) if s[0] == 'fr3_link4'][0]
    k0 = sum(len(s[2]) for s in ctx.spheres[:elbow])
    extra = None
    for k in range(k0, k0 + len(ctx.spheres[elbow][2])):
        for d in np.eye(3).tolist() + (-np.eye(3)).tolist():
            for dist in np.arange(0.06, 0.20, 0.005):
                c0 = p[k] + dist * np.array(d)
                b = (c0 - 0.04, c0 + 0.04)
                if 0.005 <= clearance(ctx, Q_GOAL, [b]) <= 0.015 and \
                        clearance(ctx, Q_START, [b]) > 0.05 and c0[2] > 0.1:
                    extra = b
                    break
            if extra is not None:
                break
        if extra is not None:
            break
    scene = boxes + ([extra] if extra is not None else [])
    pb = with_cov(scene, P_c)

    S, info = traverse(task, Q_GOAL, beta=0.1)
    risk = np.array([config_risk(task, ctx.spheres, q + ctx.m_inf, ctx.P_inf, pb) for q in S])
    rng = np.random.default_rng([seed, 6])
    q_ik = None
    for _ in range(50):
        ik, _ = random_ik_samples(task, rng, 1, clamp=True)
        if len(ik) and clearance(ctx, ik[0], scene) > 0:
            q_ik = ik[0]
            break
    near = np.argsort(np.linalg.norm(S - Q_START, axis=1))[:max(1, len(S) // 3)]
    goals = {'random IK': q_ik, 'min risk': S[int(np.argmin(risk))],
             'min risk near start': S[near[int(np.argmin(risk[near]))]]}
    if q_ik is None:
        goals.pop('random IK')
    jobs = [(gname, qg, scene, seed, trial, n_mc) for gname, qg in goals.items()
            for trial in range(n_trials)]
    rows = pmap(_e6_trial, jobs)
    table = []
    for gname in goals:
        r = [x for x in rows if x['goal'] == gname]
        f = [x for x in r if x['found']]
        table.append({'goal': gname, 'goal_risk': r[0]['goal_risk'], 'found': len(f),
                      'trials': len(r), 'nodes': summarize([x['nodes'] for x in r])['mean'],
                      'path_duration_s': summarize([x['path_duration_s'] for x in f])['mean'],
                      'mc_collision_rate': summarize([x['mc_collision_rate'] for x in f])['mean']})
    manifold = {'samples': len(S), 'status': info['status'], 'elbow_box': extra is not None,
                'start_risk': float(config_risk(task, ctx.spheres, Q_START + ctx.m_inf,
                                                ctx.P_inf, pb)),
                'risk_min': float(risk.min()), 'risk_max': float(risk.max()),
                'risk_median': float(np.median(risk))}
    return rows, table, manifold, S, risk, goals


def fig_e6(S, risk, goals, out):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    ax.plot(s, np.maximum(risk, 1e-12), color=C_LIN, lw=2)
    for (name, qg), col in zip(goals.items(), (C_NOM, C_FK, '#1757ac')):
        d = np.linalg.norm(S - qg, axis=1)
        if d.min() < 1e-6:
            i = int(np.argmin(d))
            ax.scatter([s[i]], [max(risk[i], 1e-12)], s=60, color=col, edgecolor='white',
                       linewidth=2, zorder=3, label=name)
    ax.set_yscale('log')
    ax.set_xlabel('arc length along the self-motion manifold [rad]')
    ax.set_ylabel('steady-state risk Delta')
    ax.set_title('Goal risk along the Stage 1 manifold of the goal pose', fontsize=10)
    style_axes(ax)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, 'fig_e6_goal_risk.png')


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', default='E1,E2,E3,E4,E5,E6')
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    _JOBS[0] = args.jobs
    only = {s.strip().upper() for s in args.only.split(',')}
    out = args.out
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    path = os.path.join(out, 'results.json')
    results = json.load(open(path)) if os.path.exists(path) else {}

    t0 = time.perf_counter()
    ctx = Ctx()
    _CTX[0] = ctx
    simple = make_scene(ctx, N_SIMPLE, 0, np.random.default_rng([args.seed, 100]))
    clutter = simple + make_scene(ctx, 0, N_CLUTTER - N_SIMPLE,
                                  np.random.default_rng([args.seed, 200]))
    results['meta'] = {'seed': args.seed, 'trials': args.trials, 'commit': git_commit(),
                       'date': datetime.datetime.now().isoformat(timespec='seconds'),
                       'q_start': Q_START.tolist(), 'q_goal': Q_GOAL.tolist(),
                       'plan': PLAN_KW, 'iters': ITERS, 'dt': ctx.dt, 'n_mc': N_MC,
                       'sigma_perception_m': SIGMA_PERCEPTION, 'sigma_a_m': SIGMA_A,
                       'spheres': len(ctx.radii), 'jobs': args.jobs,
                       'scenes': {'simple': [[b[0].tolist(), b[1].tolist()] for b in simple],
                                  'cluttered': [[b[0].tolist(), b[1].tolist()] for b in clutter]}}

    if 'E1' in only:
        rows, table = run_e1(ctx)
        results['E1'] = {'table': table}
        write_csv(os.path.join(out, 'tables', 'e1_noise_model.csv'), table, list(table[0].keys()))
        write_csv(os.path.join(out, 'tables', 'e1_heldout.csv'), rows, list(rows[0].keys()))
        fig_e1(ctx, table, out)
    if 'E2' in only:
        rows = run_e2(ctx, np.random.default_rng([args.seed, 2]))
        results['E2'] = {'rows': rows,
                         'bound_violations_linearised': sum(
                             x['mc_linearised'] > x['bound'] + 3 * np.sqrt(max(x['bound'], 1e-12) / x['n_mc'])
                             for x in rows),
                         'bound_violations_fk': sum(
                             x['mc_fk'] > x['bound'] + 3 * np.sqrt(max(x['bound'], 1e-12) / x['n_mc'])
                             for x in rows)}
        write_csv(os.path.join(out, 'tables', 'e2_bound_vs_mc.csv'), rows, list(rows[0].keys()))
        fig_e2(rows, out)
    for key, scene, title in (('E3', simple, 'Table 1 on the FR3: simple scene (%d boxes)' % N_SIMPLE),
                              ('E4', clutter, 'Table 2 on the FR3: cluttered scene (%d boxes)' % N_CLUTTER)):
        if key not in only:
            continue
        print(key, flush=True)
        all_rows, tables = [], {}
        for setting in ('process', 'perception'):
            rows = run_trials(ctx, scene, setting, args.trials, args.seed)
            all_rows += rows
            tables[setting] = aggregate_trials(rows)
            write_csv(os.path.join(out, 'tables', '%s_%s.csv' % (key.lower(), setting)),
                      tables[setting], list(tables[setting][0].keys()))
        results[key] = {'tables': tables,
                        'trials': [{k: v for k, v in r.items() if k != 'path'} for r in all_rows]}
        fig_table(tables, title, out, 'fig_%s_table.png' % key.lower())
        fig_paths(ctx, all_rows, scene, 'perception', out, 'fig_%s_paths.png' % key.lower())
    if 'E3' in only and 'E4' in only:
        t3 = results['E3']['tables']['process']
        t4 = results['E4']['tables']['process']
        results['scaling'] = [{'row': a['row'], 'simple_ms': a['time_per_node_ms'],
                               'cluttered_ms': b['time_per_node_ms'],
                               'factor': b['time_per_node_ms'] / a['time_per_node_ms']}
                              for a, b in zip(t3, t4)]
    if 'E5' in only:
        print('E5', flush=True)
        (rows, table), unc = run_e5(ctx, simple, args.trials, args.seed)
        results['E5'] = {'table': table, 'sigma_a_m': SIGMA_A,
                         'uncertain_box': [unc[0][0].tolist(), unc[0][1].tolist()],
                         'trials': [{k: v for k, v in r.items() if k != 'path'} for r in rows]}
        write_csv(os.path.join(out, 'tables', 'e5_uncertain_obstacles.csv'), table, list(table[0].keys()))
        fig_e5(ctx, rows, unc, out)
    if 'E6' in only:
        print('E6', flush=True)
        rows, table, manifold, S, risk, goals = run_e6(ctx, simple, args.trials, args.seed)
        results['E6'] = {'table': table, 'manifold': manifold}
        write_csv(os.path.join(out, 'tables', 'e6_goal_selection.csv'), table, list(table[0].keys()))
        fig_e6(S, risk, goals, out)

    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    print('done in %.1f s -> %s' % (time.perf_counter() - t0, path), flush=True)


if __name__ == '__main__':
    main()
