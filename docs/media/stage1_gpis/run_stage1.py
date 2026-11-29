#!/usr/bin/env python3
"""Stage 1 experiments: Jacobian-guided sampling + GPIS null-space manifold on the FR3.

Reproduces Ishigaki et al. (arXiv:2605.25770) Tables I-II and Figs. 3/4/7 on the 7-DoF FR3,
with the paper's corrections (zero-mean GP fitted to y=1, Eq. 17 sign) and the measurements
the paper skips (many targets, joint limits, projection success, l-sweep).

    python3 docs/media/stage1_gpis/run_stage1.py --targets 100
    python3 docs/media/stage1_gpis/run_stage1.py --targets 5 --only E1,F

Experiments: E1 sampling comparison, E2 manifold topology, E3 timing, E4 distance-field
accuracy vs length-scale, E5 projection quality, F figures. Results are merged into
results.json, so a partial run (--only) keeps earlier results.
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

from arm_redundancy import baseline as B  # noqa: E402
from arm_redundancy.gpis import GPIS  # noqa: E402
from arm_redundancy.sampler import find_seed, project, traverse  # noqa: E402
from arm_redundancy.task import FR3PoseTask  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

BETAS = [1.5, 1.0, 0.5, 0.1]          # paper's Table I step sizes
EPS_COV = 0.1                         # epsilon for manifold coverage [rad]
BETA_FINE = 0.01                      # dense ground-truth step [rad]
ELL_DEFAULT, SIGMA_DEFAULT = 0.2, 1e-2  # l ~ 2*beta for beta = 0.1 (E4)
ELLS = [0.1, 0.2, 0.3, 0.5, 0.8]      # E4 sweep
E4_BETAS = [0.5, 0.1]
E5_RADII = [0.25, 0.5, 1.0]
E5_QUERIES = 30
N_SUBSET = 20                         # targets used by E3-E5

# Chart palette: validated categorical slots 1-2 (blue, orange) + recessive chrome.
C_TRAV, C_RIK, C_RIKL, C_REF = '#257de0', '#f47230', '#6a4ce2', '#9a9a9a'
RIK_METHODS = (('random_ik', False), ('random_ik_limits', True))  # plain GN, limit-aware GN
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SEQ_BLUE = LinearSegmentedColormap.from_list(
    'blue', ['#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#0f4a96', '#0e3d7e'])
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    'orange', ['#fde6d8', '#f9b48b', '#f47230', '#c4521a', '#7a2e08'])
TRIPLES = [(0, 1, 2), (2, 3, 4), (4, 5, 6)]
PAIRS = [(0, 1), (2, 3), (4, 5)]


# ----------------------------------------------------------------------------- helpers

def summarize(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {'median': None, 'q25': None, 'q75': None, 'mean': None,
                'min': None, 'max': None, 'count': 0}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {'median': float(med), 'q25': float(q25), 'q75': float(q75),
            'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max()),
            'count': int(v.size)}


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


def make_targets(task, rng, n):
    """Draw reachable targets T = fk(q_ref) with q_ref uniform inside the limits.

    Each target is seeded with its own q_ref: it lies exactly on the manifold, inside the
    limits, and is uniformly distributed, so the piece under study is not biased. (A
    limit-clamped Gauss-Newton seed lands exactly on a joint limit about 30% of the time.)
    find_seed success is measured separately in seed_stats, with and without clamping.
    """
    targets = []
    for _ in range(n):
        q_ref = task.random_q(rng)
        targets.append((task.fk(q_ref), q_ref))
    return targets


def seed_stats(task, targets, rng):
    """find_seed failure rate and how often the seed sits on a joint limit, per clamp mode."""
    stats = {}
    for clamp in (False, True):
        fails, on_limit = 0, 0
        for T, _ in targets:
            task.set_target_pose(T)
            try:
                q = find_seed(task, rng, clamp=clamp)
            except RuntimeError:
                fails += 1
                continue
            on_limit += bool(np.min(np.minimum(q - task.q_lo, task.q_hi - q)) < 1e-9)
        key = 'limit_aware' if clamp else 'plain'
        stats[key] = {'failure_rate': fails / len(targets),
                      'seed_on_limit_rate': on_limit / max(len(targets) - fails, 1)}
    return stats


def ground_truth(task, T, q0):
    task.set_target_pose(T)
    G, gi = B.dense_ground_truth(task, q0, BETA_FINE)
    ok = 'max_steps' not in gi['end_reasons']
    return G, gi, ok


def sample_metrics(task, S, G, rng, n_mc=50000):
    if len(S) == 0:
        return {'mean_residual': np.nan, 'manifold_coverage': np.nan,
                'max_gap': np.nan, 'coverage_volume': np.nan}
    return {'mean_residual': float(B.mean_residual(task, S)),
            'manifold_coverage': float(B.manifold_coverage(S, G, EPS_COV)),
            'max_gap': float(B.max_gap(S, G)),
            'coverage_volume': float(B.coverage_volume(S, rng, n_mc=n_mc))}


def near_manifold_queries(G, rng, n, r):
    base = G[rng.integers(len(G), size=n)]
    d = rng.standard_normal((n, G.shape[1]))
    d /= np.linalg.norm(d, axis=1)[:, None]
    return base + r * d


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


def style_3d(ax, idx):
    ax.set_xlabel('q%d' % (idx[0] + 1), color=INK2, fontsize=8)
    ax.set_ylabel('q%d' % (idx[1] + 1), color=INK2, fontsize=8)
    ax.set_zlabel('q%d' % (idx[2] + 1), color=INK2, fontsize=8)
    ax.tick_params(colors=INK2, labelsize=7)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor('white')
        a.pane.set_edgecolor(GRID)
        a._axinfo['grid']['color'] = GRID


# ----------------------------------------------------------------------------- E1

def run_e1(task, targets, rng):
    """Table I on the FR3: Newton traversal vs random IK matched to the same n."""
    rows, skipped = [], 0
    for ti, (T, q0) in enumerate(targets):
        G, gi, ok = ground_truth(task, T, q0)
        if not ok:
            skipped += 1
            continue
        for beta in BETAS:
            X, xi = traverse(task, q0, beta)
            row = {'target': ti, 'method': 'newton', 'beta': beta, 'n': xi['n'],
                   'time_ms': xi['time_ms'], 'proj_iters': xi['proj_iters'],
                   'status': xi['status']}
            row.update(sample_metrics(task, X, G, rng))
            rows.append(row)

            for method, clamp in RIK_METHODS:
                R, ri = B.random_ik_samples(task, rng, n=xi['n'], clamp=clamp)
                row = {'target': ti, 'method': method, 'beta': beta, 'n': ri['n'],
                       'n_requested': xi['n'], 'time_ms': ri['time_ms'],
                       'attempts': ri['attempts'],
                       'success_rate': ri['n'] / max(ri['attempts'], 1)}
                row.update(sample_metrics(task, R, G, rng))
                if len(R):
                    same = B.true_distance(G, R) <= 2 * BETA_FINE
                    row['other_piece_frac'] = float(1 - same.mean())
                    row['manifold_coverage_same_piece'] = (
                        float(B.manifold_coverage(R[same], G, EPS_COV)) if same.any() else 0.0)
                rows.append(row)
        print('  E1 target %d/%d' % (ti + 1, len(targets)), flush=True)
    return rows, skipped


def aggregate_e1(rows, out):
    metrics = ['n', 'time_ms', 'mean_residual', 'manifold_coverage', 'max_gap',
               'coverage_volume', 'attempts', 'success_rate', 'other_piece_frac',
               'manifold_coverage_same_piece', 'proj_iters']
    table = []
    for method in ('newton',) + tuple(m for m, _ in RIK_METHODS):
        for beta in BETAS:
            sel = [r for r in rows if r['method'] == method and r['beta'] == beta]
            if not sel:
                continue
            line = {'method': method, 'beta': beta, 'targets': len(sel)}
            for m in metrics:
                s = summarize([r.get(m) for r in sel])
                if s['count']:
                    line[m + '_median'] = s['median']
                    line[m + '_q25'] = s['q25']
                    line[m + '_q75'] = s['q75']
            if method != 'newton':
                line['short_of_n_frac'] = float(np.mean(
                    [r['n'] < r['n_requested'] for r in sel]))
            table.append(line)
    fields = ['method', 'beta', 'targets'] + [
        m + s for m in metrics for s in ('_median', '_q25', '_q75')] + ['short_of_n_frac']
    write_csv(os.path.join(out, 'tables', 'e1_sampling.csv'), table, fields)
    return table


# ----------------------------------------------------------------------------- E2

def run_e2(task, targets, rng):
    """Topology of the FR3 self-motion manifold under real joint limits."""
    rows = []
    for ti, (T, q0) in enumerate(targets):
        G, gi, ok = ground_truth(task, T, q0)
        length = float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum())
        # Count connected pieces: trace from every random-IK solution not on a known piece.
        R, ri = B.random_ik_samples(task, rng, n=20, max_tries=2000)
        traces = [G]
        for q in R:
            if min(B.true_distance(Gk, q)[0] for Gk in traces) > 2 * BETA_FINE:
                Gk, _ = B.dense_ground_truth(task, q, BETA_FINE)
                traces.append(Gk)
        rows.append({'target': ti, 'status': gi['status'],
                     'end_reasons': '/'.join(gi['end_reasons']), 'length_rad': length,
                     'n_dense': gi['n'], 'pieces_found': len(traces),
                     'rik_solutions': len(R), 'rik_attempts': ri['attempts'],
                     'gt_complete': ok})
        print('  E2 target %d/%d' % (ti + 1, len(targets)), flush=True)
    status = {s: sum(r['status'] == s for r in rows) for s in ('closed', 'arc')}
    pieces = {}
    for r in rows:
        pieces[r['pieces_found']] = pieces.get(r['pieces_found'], 0) + 1
    summary = {'status_counts': status,
               'pieces_found_counts': {str(k): v for k, v in sorted(pieces.items())},
               'length_rad': summarize([r['length_rad'] for r in rows]),
               'find_seed': seed_stats(task, targets, rng)}
    return rows, summary


# ----------------------------------------------------------------------------- E3

def time_calls(fn, args, repeat=1):
    t0 = time.perf_counter()
    for _ in range(repeat):
        for a in args:
            fn(a)
    return 1e6 * (time.perf_counter() - t0) / (repeat * len(args))


def run_e3(task, targets, rng):
    """Table II on the FR3 plus per-query timings (paper: ~0.04 ms per projection)."""
    rows = []
    for ti, (T, q0) in enumerate(targets):
        G, _, _ = ground_truth(task, T, q0)
        for beta in (0.5, 0.1):
            X, xi = traverse(task, q0, beta)
            gp = GPIS(X, ell=ELL_DEFAULT, sigma=SIGMA_DEFAULT)
            Q = near_manifold_queries(G, rng, 500, 0.5)
            t0 = time.perf_counter()
            gp.phi(Q)
            batch_us = 1e6 * (time.perf_counter() - t0) / len(Q)
            rows.append({'target': ti, 'beta': beta, 'n': xi['n'],
                         'sampling_ms': xi['time_ms'], 'fit_ms': gp.fit_ms,
                         'phi_us': time_calls(gp.phi, Q),
                         'phi_batch_us': batch_us,
                         'grad_us': time_calls(gp.grad, Q),
                         'distance_us': time_calls(gp.distance, Q),
                         'project_us': time_calls(gp.project, Q)})
    # Fit time vs N on stacked dense traces (geometry barely matters for O(N^3) cost).
    pool = np.vstack([ground_truth(task, T, q0)[0] for T, q0 in targets])
    fit_vs_n = []
    for n in (25, 50, 100, 200, 400, 800, 1600, 3200):
        if n > len(pool):
            break
        X = pool[rng.choice(len(pool), n, replace=False)]
        best = min(GPIS(X, ell=ELL_DEFAULT, sigma=SIGMA_DEFAULT).fit_ms for _ in range(3))
        fit_vs_n.append({'n': n, 'fit_ms': best})
    summary = {}
    for beta in (0.5, 0.1):
        sel = [r for r in rows if r['beta'] == beta]
        summary['beta_%g' % beta] = {k: summarize([r[k] for r in sel]) for k in (
            'n', 'sampling_ms', 'fit_ms', 'phi_us', 'phi_batch_us', 'grad_us',
            'distance_us', 'project_us')}
    return rows, fit_vs_n, summary


# ----------------------------------------------------------------------------- E4

def run_e4(task, targets, rng):
    """Distance-field accuracy (Eq. 18) vs length-scale and sample spacing."""
    rows = []
    for ti, (T, q0) in enumerate(targets):
        G, _, ok = ground_truth(task, T, q0)
        if not ok:
            continue
        for beta in E4_BETAS:
            X, _ = traverse(task, q0, beta)
            mid = 0.5 * (X[1:] + X[:-1])
            for ell in ELLS:
                gp = GPIS(X, ell=ell, sigma=SIGMA_DEFAULT)
                rmse, bins = B.distance_rmse(gp, G, rng, n_query=1000)
                rows.append({'target': ti, 'beta': beta, 'ell': ell, 'n': len(X),
                             'rmse': float(rmse),
                             **{'rmse_' + k: float(v) for k, v in bins.items()},
                             'phi_samples_min': float(gp.phi(X).min()),
                             'phi_mid_min': float(gp.phi(mid).min()) if len(mid) else np.nan})
    table = []
    for beta in E4_BETAS:
        for ell in ELLS:
            sel = [r for r in rows if r['beta'] == beta and r['ell'] == ell]
            line = {'beta': beta, 'ell': ell, 'targets': len(sel)}
            for k in [k for k in sel[0] if k.startswith('rmse') or k.startswith('phi')]:
                s = summarize([r[k] for r in sel])
                line[k + '_median'] = s['median']
                line[k + '_q25'] = s['q25']
                line[k + '_q75'] = s['q75']
            table.append(line)
    fields = list(table[0].keys())
    write_csv(os.path.join(HERE_OUT[0], 'tables', 'e4_distance_field.csv'), table, fields)
    return rows, table


# ----------------------------------------------------------------------------- E5

def run_e5(task, targets, rng):
    """Projection onto the manifold from off-manifold starts (paper Sec. IV-C)."""
    rows = []
    for ti, (T, q0) in enumerate(targets):
        G, _, ok = ground_truth(task, T, q0)
        if not ok:
            continue
        X, _ = traverse(task, q0, 0.1)
        gp = GPIS(X, ell=ELL_DEFAULT, sigma=SIGMA_DEFAULT)
        for r in E5_RADII:
            for qs in near_manifold_queries(G, rng, E5_QUERIES, r):
                r0 = np.linalg.norm(task.residual(qs))
                d0 = B.true_distance(G, qs)[0]
                t0 = time.perf_counter()
                qg = gp.project(qs)
                t_gp = 1e6 * (time.perf_counter() - t0)
                qgn, it_gn, ok_gn = project(task, qg)
                qn, it_n, ok_n = project(task, qs)
                rows.append({
                    'target': ti, 'radius': r, 'start_dist': d0, 'start_residual': r0,
                    'gp_us': t_gp,
                    'gp_residual_ratio': np.linalg.norm(task.residual(qg)) / r0,
                    'gp_dist_after': B.true_distance(G, qg)[0],
                    'gp_newton_ok': bool(ok_gn), 'gp_newton_iters': it_gn,
                    'gp_newton_same_piece': bool(ok_gn and B.true_distance(G, qgn)[0] <= 0.02),
                    'gp_newton_in_limits': bool(ok_gn and task.in_limits(qgn)),
                    'newton_ok': bool(ok_n), 'newton_iters': it_n,
                    'newton_same_piece': bool(ok_n and B.true_distance(G, qn)[0] <= 0.02),
                    'newton_in_limits': bool(ok_n and task.in_limits(qn))})
    table = []
    for r in E5_RADII:
        sel = [x for x in rows if x['radius'] == r]
        line = {'radius': r, 'queries': len(sel)}
        for k in ('gp_newton_ok', 'gp_newton_same_piece', 'gp_newton_in_limits',
                  'newton_ok', 'newton_same_piece', 'newton_in_limits'):
            line[k + '_rate'] = float(np.mean([x[k] for x in sel]))
        for k in ('gp_residual_ratio', 'gp_dist_after', 'start_dist', 'gp_us'):
            line[k + '_median'] = summarize([x[k] for x in sel])['median']
        for k in ('gp_newton_iters', 'newton_iters'):
            line[k + '_median'] = summarize(
                [x[k] for x in sel if x[k.replace('iters', 'ok')]])['median']
        table.append(line)
    write_csv(os.path.join(HERE_OUT[0], 'tables', 'e5_projection.csv'), table,
              list(table[0].keys()))
    return rows, table


# ----------------------------------------------------------------------------- figures

def fig_samples(task, T, q0, rng, out):
    """Fig. 3 analogue: traversal vs random IK in joint triples, dense trace as reference."""
    G, _, _ = ground_truth(task, T, q0)
    X, xi = traverse(task, q0, 0.5)
    R, _ = B.random_ik_samples(task, rng, n=xi['n'], max_tries=4000, clamp=True)
    fig = plt.figure(figsize=(12, 4))
    for k, idx in enumerate(TRIPLES):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.plot(*G[:, idx].T, color=C_REF, linewidth=2, label='dense trace (this piece)')
        ax.scatter(*X[:, idx].T, color=C_TRAV, s=28, edgecolors='white', linewidths=1,
                   depthshade=False, label='Newton traversal, beta = 0.5')
        if len(R):
            ax.scatter(*R[:, idx].T, color=C_RIK, s=28, marker='^', edgecolors='white',
                       linewidths=1, depthshade=False, label='random IK (limit-aware), same n')
        style_3d(ax, idx)
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, fontsize=9,
               labelcolor=INK2)
    fig.suptitle('Samples in joint space (n = %d each); random IK lands on other pieces too'
                 % xi['n'], color=INK, fontsize=11, y=0.02)
    fig.savefig(os.path.join(out, 'figures', 'fig_samples.png'), dpi=150,
                bbox_inches='tight')
    plt.close(fig)


def fig_fields(task, T, q0, out):
    """Fig. 4/7 analogue: phi and distance on 2-D slices through a manifold point."""
    G, _, _ = ground_truth(task, T, q0)
    X, _ = traverse(task, q0, 0.1)
    gp = GPIS(X, ell=ELL_DEFAULT, sigma=SIGMA_DEFAULT)
    qm = X[len(X) // 2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), constrained_layout=True)
    res = 140
    for k, (a, b) in enumerate(PAIRS):
        ga = np.linspace(task.q_lo[a], task.q_hi[a], res)
        gb = np.linspace(task.q_lo[b], task.q_hi[b], res)
        A, Bm = np.meshgrid(ga, gb)
        Q = np.tile(qm, (res * res, 1))
        Q[:, a], Q[:, b] = A.ravel(), Bm.ravel()
        phi = gp.phi(Q).reshape(res, res)
        dist = gp.distance(Q).reshape(res, res)
        for row, (field, cmap, label) in enumerate(
                ((phi, SEQ_BLUE, 'phi (GP field)'), (dist, SEQ_ORANGE, 'd (Eq. 18) [rad]'))):
            ax = axes[row, k]
            im = ax.pcolormesh(A, Bm, field, cmap=cmap, shading='auto')
            ax.plot(G[:, a], G[:, b], color=INK, linewidth=1, alpha=0.6)
            ax.scatter(X[:, a], X[:, b], s=10, color=INK, zorder=3)
            ax.scatter([qm[a]], [qm[b]], s=60, facecolors='none', edgecolors=INK,
                       linewidths=1.5, zorder=4)
            ax.set_xlabel('q%d [rad]' % (a + 1))
            ax.set_ylabel('q%d [rad]' % (b + 1))
            style_axes(ax)
            ax.grid(False)
            cb = fig.colorbar(im, ax=ax, shrink=0.85)
            cb.set_label(label, color=INK2, fontsize=8)
            cb.ax.tick_params(colors=INK2, labelsize=7)
    fig.suptitle('Slices through one manifold point (circled); line = dense trace projected '
                 'onto the pair, dots = samples', color=INK, fontsize=11)
    fig.savefig(os.path.join(out, 'figures', 'fig_fields.png'), dpi=150)
    plt.close(fig)


def fig_projection(task, T, q0, rng, out):
    """Fig. 7b analogue: GP one-step projection then Newton, from three starts."""
    G, _, _ = ground_truth(task, T, q0)
    X, _ = traverse(task, q0, 0.1)
    gp = GPIS(X, ell=ELL_DEFAULT, sigma=SIGMA_DEFAULT)
    starts = near_manifold_queries(G, rng, 3, 0.8)
    paths = []
    for qs in starts:
        qg = gp.project(qs)
        qn, _, _ = project(task, qg)
        paths.append(np.array([qs, qg, qn]))
    fig = plt.figure(figsize=(12, 4))
    for k, idx in enumerate(TRIPLES):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.plot(*G[:, idx].T, color=C_REF, linewidth=2, label='manifold (dense trace)')
        for j, P in enumerate(paths):
            ax.plot(*P[:2][:, idx].T, color=C_TRAV, linewidth=2,
                    label='GP one-step projection' if j == 0 else None)
            ax.plot(*P[1:][:, idx].T, color=C_RIK, linewidth=2,
                    label='Newton refinement' if j == 0 else None)
            ax.scatter(*P[0][list(idx)], color=INK, s=20, label='start' if j == 0 else None)
        style_3d(ax, idx)
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, frameon=False, fontsize=9,
               labelcolor=INK2)
    fig.savefig(os.path.join(out, 'figures', 'fig_projection.png'), dpi=150,
                bbox_inches='tight')
    plt.close(fig)


def fig_e1(table, out):
    panels = [('time_ms', 'sampling time [ms]'), ('manifold_coverage', 'manifold coverage'),
              ('max_gap', 'max gap [rad]'), ('coverage_volume', "coverage volume (paper's)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    x = np.arange(len(BETAS))
    for ax, (m, label) in zip(axes, panels):
        for method, color, off, name, mk in (
                ('newton', C_TRAV, -0.12, 'Newton traversal', 'o'),
                ('random_ik', C_RIK, 0.0, 'random IK, plain GN (paper-style)', '^'),
                ('random_ik_limits', C_RIKL, 0.12, 'random IK, limit-aware GN', 's')):
            sel = [r for r in table if r['method'] == method]
            med = np.array([r.get(m + '_median', np.nan) for r in sel], dtype=float)
            lo = med - np.array([r.get(m + '_q25', np.nan) for r in sel], dtype=float)
            hi = np.array([r.get(m + '_q75', np.nan) for r in sel], dtype=float) - med
            ax.errorbar(x + off, med, yerr=[lo, hi], color=color, marker=mk, markersize=6,
                        linewidth=2, capsize=3, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(['%g' % b for b in BETAS])
        ax.set_xlabel('beta [rad] (random IK: n matched)')
        ax.set_title(label, fontsize=10)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle('E1: sampling on the FR3, median and interquartile range over targets',
                 color=INK, fontsize=11)
    fig.savefig(os.path.join(out, 'figures', 'fig_e1_sampling.png'), dpi=150)
    plt.close(fig)


def fig_e2(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    L = [r['length_rad'] for r in rows]
    axes[0].hist(L, bins=20, color=C_TRAV, edgecolor='white', linewidth=2)
    axes[0].set_xlabel('length of the seeded piece [rad]')
    axes[0].set_ylabel('targets')
    n_closed = sum(r['status'] == 'closed' for r in rows)
    axes[0].set_title('%d of %d pieces are arcs cut by joint limits'
                      % (len(rows) - n_closed, len(rows)), fontsize=10)
    counts = {}
    for r in rows:
        counts[r['pieces_found']] = counts.get(r['pieces_found'], 0) + 1
    ks = sorted(counts)
    axes[1].bar(ks, [counts[k] for k in ks], width=0.6, color=C_TRAV, edgecolor='white',
                linewidth=2)
    axes[1].set_xticks(ks)
    axes[1].set_xlabel('connected pieces found (seed + 20 random IK solutions)')
    axes[1].set_ylabel('targets')
    axes[1].set_title('pieces per target (a lower bound)', fontsize=10)
    for ax in axes:
        style_axes(ax)
    fig.suptitle('E2: topology of the FR3 self-motion manifold under joint limits',
                 color=INK, fontsize=11)
    fig.savefig(os.path.join(out, 'figures', 'fig_e2_topology.png'), dpi=150)
    plt.close(fig)


def fig_e3(fit_vs_n, out):
    n = np.array([r['n'] for r in fit_vs_n], dtype=float)
    t = np.array([r['fit_ms'] for r in fit_vs_n])
    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    ax.loglog(n, t, color=C_TRAV, marker='o', markersize=6, linewidth=2, label='GP fit')
    ref = t[-1] * (n / n[-1]) ** 3
    ax.loglog(n, ref, color=C_REF, linestyle='--', linewidth=1.5, label='O(N^3) reference')
    ax.set_xlabel('samples N')
    ax.set_ylabel('fit time [ms]')
    ax.set_title('E3: GP construction time vs N', fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    style_axes(ax)
    fig.savefig(os.path.join(out, 'figures', 'fig_e3_fit_time.png'), dpi=150)
    plt.close(fig)


def fig_e4(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for beta, color in zip(E4_BETAS, (C_TRAV, C_RIK)):
        sel = [r for r in table if r['beta'] == beta]
        ells = [r['ell'] for r in sel]
        for ax, k in zip(axes, ('rmse', 'phi_mid_min')):
            med = np.array([r[k + '_median'] for r in sel])
            lo = med - np.array([r[k + '_q25'] for r in sel])
            hi = np.array([r[k + '_q75'] for r in sel]) - med
            ax.errorbar(ells, med, yerr=[lo, hi], color=color, marker='o', markersize=6,
                        linewidth=2, capsize=3, label='beta = %g' % beta)
    axes[0].set_ylabel('distance RMSE [rad]')
    axes[0].set_title('distance-field error (queries within 1 rad)', fontsize=10)
    axes[1].set_ylabel('min phi between neighbouring samples')
    axes[1].set_title('is the manifold one tube? (near 1 = yes)', fontsize=10)
    for ax in axes:
        ax.set_xlabel('length-scale l [rad]')
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle('E4: GPIS distance field vs length-scale', color=INK, fontsize=11)
    fig.savefig(os.path.join(out, 'figures', 'fig_e4_lengthscale.png'), dpi=150)
    plt.close(fig)


def fig_e5(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    x = np.arange(len(table))
    w = 0.36
    for off, key, color, name in ((-w / 2, 'newton_same_piece_rate', C_RIK, 'Newton alone'),
                                  (w / 2, 'gp_newton_same_piece_rate', C_TRAV,
                                   'GP step, then Newton')):
        vals = [r[key] for r in table]
        axes[0].bar(x + off, vals, width=w - 0.02, color=color, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(['%g' % r['radius'] for r in table])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel('fraction converged onto this piece')
    axes[0].set_title('projection success', fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    axes[1].bar(x, [r['gp_residual_ratio_median'] for r in table], width=0.5, color=C_TRAV)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(['%g' % r['radius'] for r in table])
    axes[1].set_ylabel('task residual after / before')
    axes[1].set_title('GP one-step projection alone (median)', fontsize=10)
    for ax in axes:
        ax.set_xlabel('start distance from manifold [rad]')
        style_axes(ax)
    fig.suptitle('E5: projecting onto the manifold', color=INK, fontsize=11)
    fig.savefig(os.path.join(out, 'figures', 'fig_e5_projection.png'), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

HERE_OUT = [HERE]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--targets', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', default='E1,E2,E3,E4,E5,F')
    ap.add_argument('--out', default=HERE)
    args = ap.parse_args()
    only = {s.strip().upper() for s in args.only.split(',')}
    out = args.out
    HERE_OUT[0] = out
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)

    path = os.path.join(out, 'results.json')
    results = json.load(open(path)) if os.path.exists(path) else {}

    task = FR3PoseTask()
    t0 = time.perf_counter()
    targets = make_targets(task, np.random.default_rng([args.seed, 0]), args.targets)
    subset = targets[:N_SUBSET]
    print('targets: %d' % len(targets), flush=True)
    results['meta'] = {'seed': args.seed, 'targets': len(targets), 'target_seed': 'q_ref',
                       'subset_targets': len(subset), 'commit': git_commit(),
                       'date': datetime.datetime.now().isoformat(timespec='seconds'),
                       'betas': BETAS, 'eps_cov': EPS_COV, 'beta_fine': BETA_FINE,
                       'ell_default': ELL_DEFAULT, 'sigma_default': SIGMA_DEFAULT}

    if 'E1' in only:
        rows, skipped = run_e1(task, targets, np.random.default_rng([args.seed, 1]))
        results['E1'] = {'table': aggregate_e1(rows, out), 'skipped_incomplete_gt': skipped}
        write_csv(os.path.join(out, 'tables', 'e1_rows.csv'), rows, sorted(
            {k for r in rows for k in r}))
        fig_e1(results['E1']['table'], out)
    if 'E2' in only:
        rows, summary = run_e2(task, targets, np.random.default_rng([args.seed, 2]))
        results['E2'] = summary
        write_csv(os.path.join(out, 'tables', 'e2_topology.csv'), rows, list(rows[0].keys()))
        fig_e2(rows, out)
    if 'E3' in only:
        rows, fit_vs_n, summary = run_e3(task, subset, np.random.default_rng([args.seed, 3]))
        results['E3'] = {'summary': summary, 'fit_vs_n': fit_vs_n}
        write_csv(os.path.join(out, 'tables', 'e3_timing.csv'), rows, list(rows[0].keys()))
        fig_e3(fit_vs_n, out)
    if 'E4' in only:
        rows, table = run_e4(task, subset, np.random.default_rng([args.seed, 4]))
        results['E4'] = {'table': table}
        fig_e4(table, out)
    if 'E5' in only:
        rows, table = run_e5(task, subset, np.random.default_rng([args.seed, 5]))
        results['E5'] = {'table': table}
        fig_e5(table, out)
    if 'F' in only:
        T, q0 = targets[0]
        fig_samples(task, T, q0, np.random.default_rng([args.seed, 6]), out)
        fig_fields(task, T, q0, out)
        fig_projection(task, T, q0, np.random.default_rng([args.seed, 7]), out)

    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    print('done in %.1f s -> %s' % (time.perf_counter() - t0, path), flush=True)


if __name__ == '__main__':
    main()
