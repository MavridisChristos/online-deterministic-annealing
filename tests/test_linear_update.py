"""
linear_update=True (O(K) per observation) must reproduce linear_update=False (original O(K^2) update):
same number of samples, codevectors and splits at every level, and codebooks equal up to floating-point rounding.

Run from the repository root:
    python -m tests.test_linear_update          (or: python -m pytest tests/test_linear_update.py)
"""
import pickle
import time
import numpy as np
from online_deterministic_annealing.oda import ODA


def _blobs(n_per=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[i, j] for i in range(3) for j in range(3)], float) * 3
    X = np.vstack([c + 0.3 * rng.standard_normal((n_per, 2)) for c in centers])
    X = X[rng.permutation(len(X))]
    return [[x] for x in X], [np.array(0).reshape(1) for _ in X], [0] * len(X)


def _train(data, linear, jit, **kw):
    np.random.seed(13)                       # perturbations use the global numpy generator
    clf = ODA(verbose=0, jit=jit, linear_update=linear, **kw)
    t0 = time.perf_counter()
    clf.fit(train_data_x=data[0], train_data_y=data[1], train_labels=data[2])
    return clf, time.perf_counter() - t0


def _compare(a, b, tol):
    assert a.myLoops == b.myLoops, "different number of samples per level"
    assert a.myTreeK == b.myTreeK, "different number of codevectors per level"
    assert len(a.myX) == len(b.myX)
    diff = 0.0
    for xa, xb in zip(a.myX, b.myX):
        assert len(xa) == len(xb)
        if len(xa):
            diff = max(diff, float(np.max(np.abs(np.array(xa) - np.array(xb)))))
    cb_a, cb_b = a.codebook()[0], b.codebook()[0]
    assert len(cb_a) == len(cb_b)
    diff = max(diff, float(np.max(np.abs(np.array(cb_a) - np.array(cb_b)))))
    assert diff < tol, f"codebooks differ by {diff}"
    return diff


CLUSTERING = dict(observe_xy=[0], layers=[0], Kmax=[16], Tmax=[0.9], Tmin=[1e-2], gamma_schedule=[[0.8, 0.8]],
                  gamma_steady=[0.8], error_type=[0], error_threshold=[0.0], perturb_param=[1e-1],
                  effective_neighborhood=[1e-0], em_convergence=[1e-1])


def test_clustering_jit():
    data = _blobs()
    (a, ta), (b, tb) = _train(data, False, True, **CLUSTERING), _train(data, True, True, **CLUSTERING)
    return _compare(a, b, 1e-9), ta, tb, len(b.codebook()[0])


def test_clustering_python():
    data = _blobs(n_per=40)
    (a, ta), (b, tb) = _train(data, False, False, **CLUSTERING), _train(data, True, False, **CLUSTERING)
    return _compare(a, b, 1e-9), ta, tb, len(b.codebook()[0])


def test_demo_classification_jit():
    """The tree-structured classification demo (tests/demo.py parameters)."""
    with open('./tests/utils/data.pkl', mode='rb') as file:
        train_data, train_labels, _, _ = pickle.load(file)
    data = ([[td[r] for r in range(2)] for td in train_data],
            [np.array(0).reshape(1) for _ in train_data], train_labels)
    kw = dict(observe_xy=[0.5], layers=[1], Kmax=[16, 5, 5], timeline_limit=1e3, error_type=[0],
              error_threshold=[0.002], error_threshold_count=[2], Tmax=[0.9, 1e-1, 1e-2], Tmin=[1e-2, 1e-2, 5e-4],
              gamma_schedule=[[0.1, 0.5], [], []], gamma_steady=[0.8], lvq=[0], px_cut=[1e-6], perturb_param=[1e-1],
              effective_neighborhood=[1e-0], em_convergence=[1e-1], convergence_counter_threshold=[5],
              stop_separation=[1e6 - 1], convergence_loops=[0], bb_init=[0.9], bb_step=[0.9], Bregman_phi=['phi_Eucl'])
    (a, ta), (b, tb) = _train(data, False, True, **kw), _train(data, True, True, **kw)
    return _compare(a, b, 1e-6), ta, tb, len(b.codebook()[0])


if __name__ == "__main__":
    for t in (test_clustering_jit, test_clustering_python, test_demo_classification_jit):
        diff, ta, tb, K = t()
        print(f"{t.__name__}: OK  max |difference| = {diff:.2e},  K = {K},  "
              f"time original {ta:.2f}s  linear {tb:.2f}s")
