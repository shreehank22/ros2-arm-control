import time
import numpy as np
from scipy.spatial import cKDTree
from arm_redundancy.sampler import gauss_newton_seed, traverse

def random_ik_samples(task,rng,n,max_tries=None,**kw):

    start_time = time.perf_counter()
    samples = []
    attempts = 0

    if max_tries is None:
        max_tries = 20*n

    while len(samples) < n and attempts < max_tries:
     
        q, ok = gauss_newton_seed(task, task.random_q(rng), **kw)
        attempts += 1

        if ok and task.in_limits(q):
            samples.append(q)

    return np.array(samples), {'n': len(samples), 'attempts': attempts, 'time_ms': (time.perf_counter() - start_time)*1e3}

def dense_ground_truth(task,q_seed,beta_fine=0.01):

    return traverse(task,q_seed,beta=beta_fine,eps=1e-6,max_steps=20000)


def true_distance(G,Q):
    
    tree = cKDTree(G)
    d, _ = tree.query(np.atleast_2d(Q))
    return d


def mean_residual(task,X):
    
    return np.mean([np.linalg.norm(task.residual(x)) for x in X])

def coverage_volume(X, rng, eps=0.5,n_mc = 200000):
    """Estimate the volume of the epsilon-neighborhood of X using Monte Carlo sampling."""

    # Box around the samples, widened by eps on each side
    q_lo = X.min(axis=0) - eps
    q_hi = X.max(axis=0) + eps
    q_range = q_hi - q_lo

    # Sample points uniformly in the box
    Q_mc = rng.uniform(q_lo, q_hi, size=(n_mc, X.shape[1]))

    # Compute the distance from each sampled point to the nearest point in X
    d = true_distance(X, Q_mc)

    # Count how many points are within eps of X
    n_inside = np.sum(d <= eps)

    # Estimate the volume of the epsilon-neighborhood
    volume_box = np.prod(q_range)
    volume_estimate = (n_inside / n_mc) * volume_box

    return volume_estimate

def manifold_coverage(X,G,eps):

    return np.mean(true_distance(X, G) <= eps)

def max_gap(X,G):

    return true_distance(X, G).max()

def distance_rmse(gp,G,rng,n_query=2000,r_max=1.0,n_bins=4):

    # Queries: random ground-truth point + random unit direction * random radius
    base = G[rng.integers(len(G), size=n_query)]
    direction = rng.standard_normal((n_query, G.shape[1]))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    radius = rng.uniform(0, r_max, n_query)
    Q = base + radius[:, None]*direction

    d_true = true_distance(G, Q)
    err = gp.distance(Q) - d_true
    rmse = np.sqrt(np.mean(err**2))

    # RMSE per radius bin: Eq. 18 should be accurate near the manifold, worse far away
    edges = np.linspace(0, r_max, n_bins + 1)
    bins = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d_true >= lo) & (d_true < hi)
        bins['%.2f-%.2f' % (lo, hi)] = np.sqrt(np.mean(err[m]**2)) if m.any() else np.nan

    return rmse, bins
