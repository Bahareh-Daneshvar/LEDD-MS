"""Input generators for the twelve development scenarios in Supplement S3.

These routines preserve the original draws and block order. Onsets and
target features are used to score outputs after the monitor has run.
"""
from typing import Optional
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

CFG = SimpleNamespace(scored_chunk_size=250, real_chunk_size=300, init_chunks=4,
    min_pre_drift_eval_chunks=6, no_drift_tolerance=2, semireal_event1_severity=1.40,
    semireal_event2_severity=0.90, semireal_standardize_injection=True)


def stream(name, chunks, drift_points, true_features):
    return SimpleNamespace(name=name, x=np.asarray(chunks, float), onsets=drift_points,
                           targets=[list(map(int, true_features[b])) for b in drift_points])


def split_chunks(X: np.ndarray, chunk_size: int, n_chunks: Optional[int] = None) -> list[np.ndarray]:
    X = np.asarray(X, float)
    chunks = []
    total = len(X) // chunk_size
    if n_chunks is not None:
        total = min(total, int(n_chunks))
    for i in range(total):
        chunks.append(np.asarray(X[i * chunk_size:(i + 1) * chunk_size], float))
    return chunks


def choose_var_features(X: np.ndarray, k: int, avoid: Optional[list[int]] = None) -> list[int]:
    avoid = set(avoid or [])
    v = np.nanvar(np.asarray(X, float), axis=0)
    order = [int(i) for i in np.argsort(-v) if int(i) not in avoid]
    return order[:int(k)]


def robust_center_scale_matrix(X: np.ndarray):

    X = np.asarray(X, float)
    center = np.nanmedian(X, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(X - center), axis=0)
    std = np.nanstd(X, axis=0)
    scale = np.where(np.isfinite(mad) & (mad > 1e-8), mad, std)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    center = np.where(np.isfinite(center), center, 0.0)
    return center.astype(float), scale.astype(float)


def get_reference_kmeans(init_X: np.ndarray, n_clusters: int = 2, seed: int = 42):
    n_clusters = int(max(2, min(n_clusters, max(2, len(init_X) // 50))))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=5, batch_size=min(512, len(init_X)))
    labels = km.fit_predict(init_X)
    centers = np.asarray(km.cluster_centers_, float)
    return km, labels, centers


def perturb_local_chunk(X_chunk: np.ndarray, selector: np.ndarray, features: list[int], mode: str, rng: np.random.Generator,
                        severity: float = 1.0, global_features: Optional[list[int]] = None, global_scale: float = 0.0,
                        standardize: bool = False, center: Optional[np.ndarray] = None, scale: Optional[np.ndarray] = None):

    Xp = np.asarray(X_chunk, float).copy()
    if standardize:
        if center is None or scale is None:
            raise ValueError("standardize=True requires center and scale.")
        center = np.asarray(center, float)
        scale = np.asarray(scale, float)
        scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
        Z = (Xp - center) / scale
        Zp = perturb_local_chunk(
            Z, selector, features, mode, rng,
            severity=severity, global_features=global_features, global_scale=global_scale,
            standardize=False,
        )
        return Zp * scale + center

    selector = np.asarray(selector, bool)
    idx = np.where(selector)[0]
    if len(idx) == 0:
        return Xp
    if mode == "mean":
        Xp[np.ix_(idx, features)] += severity * rng.normal(0.8, 0.15, size=(len(idx), len(features)))
    elif mode == "cov":
        for f in features:
            Xp[idx, f] += severity * rng.normal(0.0, 1.2 + 0.2 * abs(f), size=len(idx))
            Xp[idx, f] *= (1.0 + 0.4 * severity)
    elif mode == "sparse":
        half = max(1, len(features) // 2)
        f1, f2 = features[:half], features[half:]
        if f1:
            Xp[np.ix_(idx, f1)] += severity * rng.normal(1.1, 0.2, size=(len(idx), len(f1)))
        if f2:
            Xp[np.ix_(idx, f2)] *= (1.0 + 0.55 * severity)
    elif mode == "mixed":
        Xp[np.ix_(idx, features)] += severity * rng.normal(0.7, 0.2, size=(len(idx), len(features)))
        Xp[np.ix_(idx, features)] *= (1.0 + 0.25 * severity)
    else:
        raise ValueError(f"Unknown perturbation mode: {mode}")
    if global_features and global_scale > 0:
        Xp[:, global_features] += global_scale * rng.normal(0.15, 0.05, size=(len(Xp), len(global_features)))
    return Xp


def _gaussian_chunks(centers: list[np.ndarray], covs: list[np.ndarray], weights: list[float], n_chunks: int,
                     chunk_size: int, seed: int):

    rng = np.random.default_rng(seed)
    centers = [np.asarray(c, float) for c in centers]
    covs = [np.asarray(c, float) for c in covs]
    d = len(centers[0])
    w = np.asarray(weights, float) / np.sum(weights)

    diag_scales = []
    for cov in covs:
        if cov.ndim == 1:
            diag_scales.append(np.sqrt(np.maximum(cov, 1e-12)))
        elif cov.ndim == 2 and np.allclose(cov, np.diag(np.diag(cov))):
            diag_scales.append(np.sqrt(np.maximum(np.diag(cov), 1e-12)))
        else:
            diag_scales.append(None)

    chunks = []
    for _ in range(n_chunks):
        comps = rng.choice(len(centers), size=chunk_size, p=w)
        X = np.zeros((chunk_size, d), float)
        for k in range(len(centers)):
            idx = np.where(comps == k)[0]
            if len(idx):
                if diag_scales[k] is not None:
                    X[idx] = centers[k] + rng.normal(0.0, 1.0, size=(len(idx), d)) * diag_scales[k]
                else:
                    X[idx] = rng.multivariate_normal(centers[k], covs[k], size=len(idx))
        chunks.append(X)
    return chunks


def _make_reference_clusters(X_init: np.ndarray, seed: int, n_clusters: int = 3):
    km, labels, centers = get_reference_kmeans(X_init, n_clusters=n_clusters, seed=seed)
    return km, labels, centers


def fill_truth_maps(n_chunks: int, intervals: list[tuple[int, int]], features_per_event, clusters_per_event, severities=None):
    true_features: dict[int, list[int]] = {}
    true_cluster: dict[int, int] = {}
    true_signs: dict[int, dict[int, int]] = {}
    severity_map: dict[int, float] = {}
    severities = severities or [1.0] * len(intervals)
    for i, (b, e) in enumerate(intervals):
        feats = list(map(int, features_per_event[i]))
        clu = int(clusters_per_event[i]) if clusters_per_event[i] is not None else None
        sev = float(severities[i])
        for t in range(b, e + 1):
            true_features[t] = feats
            if clu is not None:
                true_cluster[t] = clu
            true_signs[t] = {int(f): 1 for f in feats}
            severity_map[t] = sev
    return true_features, true_signs, true_cluster, severity_map


def _gas_class_composition_counts(y: np.ndarray, chunk_size: int) -> dict[int, int]:

    classes, counts = np.unique(np.asarray(y, int), return_counts=True)
    exact = counts / counts.sum() * int(chunk_size)
    allocation = np.floor(exact).astype(int)
    remainder = int(chunk_size) - int(allocation.sum())
    order = np.argsort(-(exact - allocation))
    allocation[order[:remainder]] += 1
    return {int(label): int(n) for label, n in zip(classes, allocation)}


def _gas_composition_matched_chunks(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_chunks: int,
    chunk_size: int,
):

    rng = np.random.default_rng(int(seed))
    allocation = _gas_class_composition_counts(y, chunk_size)
    pools, positions = {}, {}
    for label, per_chunk in allocation.items():
        indices = np.where(np.asarray(y, int) == int(label))[0].copy()
        rng.shuffle(indices)
        required = int(per_chunk * n_chunks)
        if len(indices) < required:
            raise ValueError(
                f"Gas class {label}: {len(indices)} rows available, {required} required."
            )
        pools[label] = indices[:required]
        positions[label] = 0

    X_chunks, y_chunks = [], []
    for _ in range(int(n_chunks)):
        selected = []
        for label, per_chunk in allocation.items():
            start = positions[label]
            selected.extend(pools[label][start:start + per_chunk].tolist())
            positions[label] += per_chunk
        selected = np.asarray(selected, dtype=int)
        rng.shuffle(selected)
        X_chunks.append(np.asarray(X[selected], dtype=float))
        y_chunks.append(np.asarray(y[selected], dtype=int))
    return X_chunks, y_chunks, allocation


def _gas_reference_robust_z(chunks, init_chunks: int = 4, clip: float = 10.0):

    X_init = np.vstack(chunks[:int(init_chunks)])
    center = np.median(X_init, axis=0)
    mad = 1.4826 * np.median(np.abs(X_init - center), axis=0)
    std = np.std(X_init, axis=0)
    scale = np.where(np.isfinite(mad) & (mad > 1e-8), mad, std)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    transformed = [
        np.clip((np.asarray(chunk, float) - center) / scale, -clip, clip)
        for chunk in chunks
    ]
    return transformed, center, scale


def _gas_sensor16_representation(robust_z_chunks):

    result = []
    for chunk in robust_z_chunks:
        grouped = np.asarray(chunk, float).reshape(len(chunk), 16, 8)
        ordered = np.sort(grouped, axis=2)

        result.append(ordered[:, :, 1:-1].mean(axis=2))
    return result


def build_icd3_local_mean_twoevent(seed: int = 42, cfg = CFG):
    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 28, cfg.scored_chunk_size
    onset1, onset2 = 12, 20
    intervals = [(12, 14), (20, 22)]
    centers = [np.array([-2.2, 0.0]), np.array([2.0, 0.2])]
    covs = [np.diag([0.55, 0.45]), np.diag([0.60, 0.55])]
    chunks = _gaussian_chunks(centers, covs, [0.55, 0.45], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack(centers)
    feats = [[0, 1], [0, 1]]
    clus = [1, 0]
    severities = [0.9, 0.8]
    for t in range(n_chunks):
        X = chunks[t]
        if 12 <= t <= 14:
            target = rng.random(len(X)) < 0.55
            target &= (np.linalg.norm(X - centers[1], axis=1) < 1.9)
            chunks[t] = perturb_local_chunk(X, target, feats[0], mode="mean", rng=rng, severity=0.95)
        if 20 <= t <= 22:
            X = chunks[t]
            target = rng.random(len(X)) < 0.50
            target &= (np.linalg.norm(X - centers[0], axis=1) < 1.7)
            chunks[t] = perturb_local_chunk(X, target, feats[1], mode="mean", rng=rng, severity=0.8)

    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)
    return stream('icd3_local_mean_twoevent', chunks, [onset1, onset2], tf)


def build_icd3_local_cov_twoevent(seed: int = 42, cfg = CFG):
    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 30, cfg.scored_chunk_size
    onset1, onset2 = 12, 21
    intervals = [(12, 15), (21, 24)]
    centers = [np.array([-1.8, -0.2]), np.array([1.9, 0.2])]
    covs = [np.diag([0.45, 0.35]), np.diag([0.50, 0.40])]
    chunks = _gaussian_chunks(centers, covs, [0.52, 0.48], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack(centers)
    feats = [[0], [1]]
    clus = [1, 0]
    severities = [1.0, 0.9]
    for t in range(n_chunks):
        X = chunks[t]
        if 12 <= t <= 15:
            target = (np.linalg.norm(X - centers[1], axis=1) < 1.8) & (rng.random(len(X)) < 0.58)
            chunks[t] = perturb_local_chunk(X, target, feats[0], mode="cov", rng=rng, severity=1.0)
        if 21 <= t <= 24:
            X = chunks[t]
            target = (np.linalg.norm(X - centers[0], axis=1) < 1.8) & (rng.random(len(X)) < 0.55)
            chunks[t] = perturb_local_chunk(X, target, feats[1], mode="cov", rng=rng, severity=0.9)

    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)
    return stream('icd3_local_cov_twoevent', chunks, [onset1, onset2], tf)


def build_synth_highdim_sparse_twoevent(seed: int = 42, cfg = CFG):
    rng = np.random.default_rng(seed)
    d, n_chunks, chunk_size = 48, 32, cfg.scored_chunk_size
    onset1, onset2 = 14, 24
    intervals = [(14, 17), (24, 27)]
    centers = [np.r_[np.array([-1.3, 0.3]), np.zeros(d - 2)], np.r_[np.array([1.2, -0.2]), np.zeros(d - 2)]]
    cov = np.diag(np.r_[np.array([0.55, 0.60]), np.ones(d - 2) * 0.45])
    chunks = _gaussian_chunks(centers, [cov, cov], [0.52, 0.48], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack(centers)
    feats = [[2, 5, 8, 13], [3, 7, 12, 19]]
    clus = [1, 1]
    severities = [1.1, 1.0]
    for t in range(n_chunks):
        X = chunks[t]
        target = (np.linalg.norm(X[:, :2] - centers[1][:2], axis=1) < 1.8) & (rng.random(len(X)) < 0.62)
        if 14 <= t <= 17:
            chunks[t] = perturb_local_chunk(X, target, feats[0], mode="sparse", rng=rng, severity=1.05)
        if 24 <= t <= 27:
            X = chunks[t]
            target = (np.linalg.norm(X[:, :2] - centers[1][:2], axis=1) < 1.8) & (rng.random(len(X)) < 0.58)
            chunks[t] = perturb_local_chunk(X, target, feats[1], mode="sparse", rng=rng, severity=1.0)

    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)
    return stream('synth_highdim_sparse_twoevent', chunks, [onset1, onset2], tf)


def build_synth_small_cluster_imbalance_twoevent(seed: int = 42, cfg = CFG):
    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 30, cfg.scored_chunk_size
    onset1, onset2 = 13, 22
    intervals = [(13, 16), (22, 25)]
    centers = [np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.6, -0.4])]
    covs = [np.diag([0.55, 0.45, 0.45]), np.diag([0.22, 0.18, 0.20])]
    chunks = _gaussian_chunks(centers, covs, [0.88, 0.12], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack(centers)
    feats = [[0, 1], [1, 2]]
    clus = [1, 1]
    severities = [0.95, 1.0]
    for t in range(n_chunks):
        X = chunks[t]
        target = (np.linalg.norm(X - centers[1], axis=1) < 0.95) & (rng.random(len(X)) < 0.72)
        if 13 <= t <= 16:
            chunks[t] = perturb_local_chunk(X, target, feats[0], mode="mean", rng=rng, severity=0.95)
        if 22 <= t <= 25:
            X = chunks[t]
            target = (np.linalg.norm(X - centers[1], axis=1) < 1.0) & (rng.random(len(X)) < 0.72)
            chunks[t] = perturb_local_chunk(X, target, feats[1], mode="sparse", rng=rng, severity=1.0)

    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)
    return stream('synth_small_cluster_imbalance_twoevent', chunks, [onset1, onset2], tf)


def build_synth_recurrent_local_twoevent(seed: int = 42, cfg = CFG):
    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 30, cfg.scored_chunk_size
    onset1, onset2 = 12, 20
    intervals = [(12, 14), (20, 22)]
    centers = [np.array([-1.8, 0.0, 0.1, 0.0]), np.array([1.8, 0.2, -0.1, 0.0])]
    covs = [np.diag([0.55, 0.40, 0.45, 0.50]), np.diag([0.60, 0.35, 0.48, 0.50])]
    chunks = _gaussian_chunks(centers, covs, [0.5, 0.5], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack(centers)
    feats = [[0, 2], [0, 2]]
    clus = [1, 1]
    severities = [0.9, 0.85]
    for t in range(n_chunks):
        X = chunks[t]
        target = (np.linalg.norm(X[:, :3] - centers[1][:3], axis=1) < 1.8) & (rng.random(len(X)) < 0.58)
        if 12 <= t <= 14:
            chunks[t] = perturb_local_chunk(X, target, feats[0], mode="mean", rng=rng, severity=0.9)
        if 20 <= t <= 22:
            X = chunks[t]
            target = (np.linalg.norm(X[:, :3] - centers[1][:3], axis=1) < 1.8) & (rng.random(len(X)) < 0.58)
            chunks[t] = perturb_local_chunk(X, target, feats[1], mode="mean", rng=rng, severity=0.85)

    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)
    return stream('synth_recurrent_local_twoevent', chunks, [onset1, onset2], tf)


def _build_semireal_twoevent(name: str, X_base: np.ndarray, cfg, seed: int, chunk_size: int,
                             onset1: int, onset2: int, total_chunks: int,
                             use_group_ids: Optional[np.ndarray] = None,
                             grouping_features_removed: bool = False,
                             drift_mode1: str = "mean", drift_mode2: str = "mixed",
                             weak_global_second: bool = False,
                             notes: str = ""):
    rng = np.random.default_rng(seed)
    X = np.asarray(X_base, float)
    need_rows = int(total_chunks) * int(chunk_size)
    if len(X) < need_rows:
        min_chunks = int(max(cfg.init_chunks + cfg.min_pre_drift_eval_chunks + 8, 18))
        max_chunks = int(len(X) // int(chunk_size))
        if max_chunks < min_chunks:
            raise ValueError(
                f"{name}: not enough rows ({len(X)}) for a two-event semi-real benchmark "
                f"with chunk_size={chunk_size}; need at least {min_chunks} chunks."
            )
        orig_total, orig_onset1, orig_onset2 = int(total_chunks), int(onset1), int(onset2)
        total_chunks = int(max_chunks)
        earliest = int(cfg.init_chunks + max(2, cfg.min_pre_drift_eval_chunks) + 2)
        latest = int(total_chunks - max(4, int(cfg.no_drift_tolerance) + 3))
        latest = max(latest, earliest + 4)
        onset1 = int(min(max(onset1, earliest), latest - 4))
        onset2 = int(min(max(onset2, onset1 + max(3, int(cfg.no_drift_tolerance) + 2)), latest))
        if onset2 <= onset1:
            onset2 = int(min(latest, onset1 + 4))
        notes = (str(notes).strip() +
                 f" Adapted construction from {orig_total} chunks/onsets "
                 f"({orig_onset1},{orig_onset2}) to {total_chunks} chunks/onsets "
                 f"({onset1},{onset2}) because the uploaded CSV has {len(X)} rows.").strip()
        need_rows = int(total_chunks) * int(chunk_size)
    idx = rng.choice(len(X), size=need_rows, replace=False)
    X = X[idx]
    chunks = split_chunks(X, chunk_size=chunk_size, n_chunks=total_chunks)
    X_init = np.vstack(chunks[:cfg.init_chunks])
    km, init_labels, centers = _make_reference_clusters(X_init, seed=seed, n_clusters=3)

    _std_inject = bool(getattr(cfg, "semireal_standardize_injection", True))
    _inj_center, _inj_scale = robust_center_scale_matrix(X_init) if _std_inject else (None, None)

    if use_group_ids is not None:
        g = np.asarray(use_group_ids)[idx]
        g_chunks = [g[i * chunk_size:(i + 1) * chunk_size] for i in range(total_chunks)]
        uniq, cnt = np.unique(g_chunks[0], return_counts=True)
        good_groups = [u for u, c in zip(uniq, cnt) if c >= max(20, chunk_size // 12)]
        if len(good_groups) < 2:
            g_chunks = None
            target1, target2 = 1, 0
            ref_cluster_mode = True
        else:
            target1, target2 = int(good_groups[0]), int(good_groups[min(1, len(good_groups) - 1)])
            ref_cluster_mode = False
    else:
        g_chunks = None
        target1, target2 = 1, 0
        ref_cluster_mode = True

    features1 = choose_var_features(X_init, 4)
    features2 = choose_var_features(X_init[:, ::-1], 4)
    features2 = [X_init.shape[1] - 1 - f for f in features2]
    global_feats = choose_var_features(X_init, 2, avoid=list(set(features1 + features2)))

    drift_intervals = [(onset1, onset1 + 2), (onset2, onset2 + 2)]
    drift_points = [onset1, onset2]
    cluster_truth = {}

    for t in range(total_chunks):
        Xt = chunks[t]
        pred_ref = km.predict(Xt)
        if ref_cluster_mode:
            sel1 = (pred_ref == target1) & (rng.random(len(Xt)) < 0.62)
            sel2 = (pred_ref == target2) & (rng.random(len(Xt)) < 0.58)
            truth_cluster1, truth_cluster2 = target1, target2
        else:
            gt = g_chunks[t]
            sel1 = (gt == target1) & (rng.random(len(Xt)) < 0.62)
            sel2 = (gt == target2) & (rng.random(len(Xt)) < 0.58)
            truth_cluster1 = int(pd.Series(pred_ref[gt == target1]).mode().iloc[0]) if np.any(gt == target1) else 0
            truth_cluster2 = int(pd.Series(pred_ref[gt == target2]).mode().iloc[0]) if np.any(gt == target2) else 1
        _d_raw_local = int(X_init.shape[1]) if hasattr(X_init, "shape") else 5
        _highdim_thr   = int(getattr(cfg, "semireal_highdim_threshold", 64))
        _highdim_boost = float(getattr(cfg, "semireal_highdim_severity_multiplier", 2.0))
        _sev_base1 = float(getattr(cfg, "semireal_event1_severity", 1.40))
        _sev_base2 = float(getattr(cfg, "semireal_event2_severity", 0.90))
        _sev1 = _sev_base1 * _highdim_boost if _d_raw_local >= _highdim_thr else _sev_base1
        _sev2 = _sev_base2
        if onset1 <= t <= onset1 + 2:
            chunks[t] = perturb_local_chunk(
                Xt, sel1, features1, drift_mode1, rng=rng, severity=_sev1,
                standardize=_std_inject, center=_inj_center, scale=_inj_scale)
            cluster_truth[t] = truth_cluster1
        if onset2 <= t <= onset2 + 2:
            Xt = chunks[t]
            chunks[t] = perturb_local_chunk(
                Xt, sel2, features2, drift_mode2, rng=rng, severity=_sev2,
                global_features=global_feats if weak_global_second else None,
                global_scale=0.12 if weak_global_second else 0.0,
                standardize=_std_inject, center=_inj_center, scale=_inj_scale)
            cluster_truth[t] = truth_cluster2


    tf, ts, tc, sev = fill_truth_maps(total_chunks, drift_intervals, [features1, features2],
                                      [cluster_truth.get(onset1, 0), cluster_truth.get(onset2, 1)], [_sev1, _sev2])

    return stream(name, chunks, [onset1, onset2], tf)


def build_synth_mixed_local_global_twoevent(seed: int = 42, cfg = CFG):

    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 30, cfg.scored_chunk_size
    onset1, onset2 = 12, 21
    intervals = [(12, 15), (21, 24)]
    centers = [np.array([-2.0, 0.0, 0.1]), np.array([2.0, 0.2, -0.1])]
    covs = [np.diag([0.55, 0.45, 0.50]), np.diag([0.60, 0.40, 0.48])]
    chunks = _gaussian_chunks(centers, covs, [0.55, 0.45], n_chunks, chunk_size, seed)
    _c0, _c1 = np.array([-2.0, 0.0, 0.1]), np.array([2.0, 0.2, -0.1])
    tf, ts, tc = {}, {}, {}
    for t in range(onset1, n_chunks):
        if t < onset2:
            chunks[t] = chunks[t].copy()
            dist_c1 = np.linalg.norm(chunks[t] - _c1, axis=1)
            dist_c0 = np.linalg.norm(chunks[t] - _c0, axis=1)
            mask_c1 = dist_c1 < dist_c0
            chunks[t][mask_c1, 0] += 1.8
            chunks[t][mask_c1, 1] += 0.6
            tf[t] = [0, 1]; ts[t] = {0: +1, 1: +1}; tc[t] = 1
        else:
            chunks[t] = chunks[t].copy()
            chunks[t][:, 0] += 0.55
            chunks[t][:, 1] += 0.25
            tf[t] = [0, 1]; ts[t] = {0: +1, 1: +1}; tc[t] = -1

    return stream('synth_mixed_local_global_twoevent', chunks, [onset1, onset2], tf)


def build_synth_heavytail_local_twoevent(seed: int = 42, cfg = CFG):

    rng = np.random.default_rng(seed)
    n_chunks, chunk_size = 28, cfg.scored_chunk_size
    onset1, onset2 = 12, 20
    intervals = [(12, 15), (20, 23)]
    d = 4
    df = 3
    tf, ts, tc = {}, {}, {}
    chunks = []
    for t in range(n_chunks):
        X0 = rng.standard_t(df=df, size=(chunk_size // 2, d))
        X0[:, :2] += np.array([-1.8, 0.0])
        X1 = rng.standard_t(df=df, size=(chunk_size - chunk_size // 2, d))
        X1[:, :2] += np.array([1.8, 0.0])
        if onset1 <= t < onset2:
            X1[:, 0] += 2.5
            X1[:, 1] += 0.8
            tf[t] = [0, 1]; ts[t] = {0: +1, 1: +1}; tc[t] = 1
        elif t >= onset2:
            X0[:, 0] -= 1.5; X0[:, 1] -= 0.5
            tf[t] = [0, 1]; ts[t] = {0: -1, 1: -1}; tc[t] = 0
        chunks.append(np.vstack([X0, X1]).astype(float))

    return stream('synth_heavytail_local_twoevent', chunks, [onset1, onset2], tf)


def build_hyperplane_gradual_twoevent(seed: int = 42, cfg = CFG):

    rng = np.random.default_rng(seed)
    d, n_chunks, chunk_size = 10, 34, cfg.scored_chunk_size

    c0 = np.zeros(d); c0[0] = -2.0
    c1 = np.zeros(d); c1[0] = +2.0
    cov = np.diag(np.r_[np.array([0.6, 0.55]), np.ones(d - 2) * 0.50])

    chunks = _gaussian_chunks([c0, c1], [cov, cov], [0.5, 0.5], n_chunks, chunk_size, seed)
    true_ref_centers = np.vstack([c0, c1])

    drift1_start, drift1_end = 12, 18
    drift2_start, drift2_end = 24, 30

    for t in range(n_chunks):
        X = chunks[t].copy()

        if drift1_start <= t <= drift1_end:
            c1_mask = X[:, 0] > 0
            progress = (t - drift1_start) / max(drift1_end - drift1_start, 1)
            mag = 0.5 + progress * 1.3
            X[c1_mask, 0] += mag
            X[c1_mask, 1] += mag * 0.3
            chunks[t] = X

        if drift2_start <= t <= drift2_end:
            X = chunks[t].copy()
            c0_mask = X[:, 0] < 0
            progress = (t - drift2_start) / max(drift2_end - drift2_start, 1)
            mag = 0.6 + progress * 1.4
            X[c0_mask, 2] -= mag
            X[c0_mask, 3] += mag * 0.4
            chunks[t] = X

    onset1, onset2 = drift1_start, drift2_start
    intervals = [(drift1_start, drift1_end), (drift2_start, drift2_end)]
    feats = [[0, 1], [2, 3]]
    clus = [1, 0]
    severities = [0.9, 1.0]


    tf, ts, tc, sev = fill_truth_maps(n_chunks, intervals, feats, clus, severities)

    return stream('gradual_clustered_gaussian_twoevent', chunks, [onset1, onset2], tf)


def build_synth_dependency_only_twoevent(seed: int = 42, cfg = CFG):

    rng = np.random.default_rng(seed)
    d, n_chunks, chunk_size = 8, 28, cfg.scored_chunk_size
    onset1, onset2 = 12, 20
    intervals = [(12, 14), (20, 22)]
    chunks = []
    tf, ts, tc = {}, {}, {}
    for t in range(n_chunks):
        X = rng.normal(0.0, 1.0, size=(chunk_size, d))
        if onset1 <= t <= 14:
            z = rng.normal(0.0, 1.0, size=chunk_size)
            e = rng.normal(0.0, 1.0, size=chunk_size)
            X[:, 0] = z
            X[:, 1] = 0.88 * z + np.sqrt(1 - 0.88 ** 2) * e
            tf[t] = [0, 1]; ts[t] = {0: 0, 1: 0}; tc[t] = -1
        elif onset2 <= t <= 22:
            z = rng.normal(0.0, 1.0, size=chunk_size)
            e = rng.normal(0.0, 1.0, size=chunk_size)
            X[:, 2] = z
            X[:, 3] = -0.86 * z + np.sqrt(1 - 0.86 ** 2) * e
            tf[t] = [2, 3]; ts[t] = {2: 0, 3: 0}; tc[t] = -1
        chunks.append(X.astype(float))

    sev = {t: 0.85 for b, e in intervals for t in range(b, e + 1)}
    return stream('synth_dependency_only_twoevent', chunks, [onset1, onset2], tf)


def build_synth_cluster_local_corr_twoevent(seed: int = 42, cfg = CFG):

    rng = np.random.default_rng(seed)
    d, n_chunks, chunk_size = 8, 32, cfg.scored_chunk_size
    onset1, onset2 = 12, 22
    intervals = [(onset1, onset1 + 4), (onset2, onset2 + 4)]
    c0 = np.zeros(d); c0[0] = -2.0
    c1 = np.zeros(d); c1[0] =  2.0
    base_var = 0.45
    base_cov = np.eye(d) * base_var
    chunks = []
    tf, ts, tc = {}, {}, {}

    def _inject_corr(X, a, b, rho):
        z = rng.normal(0.0, np.sqrt(base_var), size=len(X))
        e = rng.normal(0.0, np.sqrt(base_var), size=len(X))
        X[:, a] = z
        X[:, b] = rho * z + np.sqrt(max(1.0 - rho ** 2, 1e-8)) * e
        return X

    for t in range(n_chunks):
        X0 = rng.multivariate_normal(c0, base_cov, size=chunk_size // 2)
        X1 = rng.multivariate_normal(c1, base_cov, size=chunk_size - chunk_size // 2)

        if onset1 <= t <= onset1 + 4:
            X1 = _inject_corr(X1, 2, 5, rho=0.985)
            tf[t] = [2, 5]; ts[t] = {2: 0, 5: 0}; tc[t] = 1
        elif onset2 <= t <= onset2 + 4:
            X0 = _inject_corr(X0, 3, 6, rho=-0.985)
            tf[t] = [3, 6]; ts[t] = {3: 0, 6: 0}; tc[t] = 0

        X = np.vstack([X0, X1]).astype(float)
        rng.shuffle(X)
        chunks.append(X)


    sev = {t: 0.9 for b, e in intervals for t in range(b, e + 1)}
    return stream('synth_cluster_local_corr_twoevent', chunks, [onset1, onset2], tf)


def build_gas_sensor16_balanced_twoevent(path, seed, cfg=CFG):

    X, y = load_gas(path)
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    if X.shape[1] != 128:
        raise RuntimeError(f"Expected 128 raw Gas Sensor descriptors; found {X.shape[1]}.")


    internal_seed = int(seed) + 7
    raw_chunks, y_chunks, allocation = _gas_composition_matched_chunks(
        X,
        y,
        seed=internal_seed,
        n_chunks=38,
        chunk_size=cfg.real_chunk_size,
    )
    robust_chunks, _, _ = _gas_reference_robust_z(
        raw_chunks,
        init_chunks=cfg.init_chunks,
        clip=10.0,
    )
    chunks = _gas_sensor16_representation(robust_chunks)

    X_init = np.vstack(chunks[:cfg.init_chunks])
    ranking = np.argsort(-np.var(X_init, axis=0)).astype(int).tolist()
    event1_features = ranking[:4]
    event2_local_features = ranking[4:8]
    event2_global_features = ranking[8:10]
    event2_truth_features = sorted(set(event2_local_features + event2_global_features))

    rng = np.random.default_rng(internal_seed + 991)
    onset1, onset2 = 18, 29
    intervals = [(18, 20), (29, 31)]
    center, scale = robust_center_scale_matrix(X_init)

    for chunk_id in range(len(chunks)):
        X_current = chunks[chunk_id]
        if 18 <= chunk_id <= 20:
            selector = (
                (y_chunks[chunk_id] == 1)
                & (rng.random(len(X_current)) < 0.62)
            )
            chunks[chunk_id] = perturb_local_chunk(
                X_current,
                selector,
                event1_features,
                "mixed",
                rng,
                severity=float(cfg.semireal_event1_severity),
                standardize=True,
                center=center,
                scale=scale,
            )

        if 29 <= chunk_id <= 31:
            X_current = chunks[chunk_id]
            selector = (
                (y_chunks[chunk_id] == 2)
                & (rng.random(len(X_current)) < 0.58)
            )
            chunks[chunk_id] = perturb_local_chunk(
                X_current,
                selector,
                event2_local_features,
                "sparse",
                rng,
                severity=float(cfg.semireal_event2_severity),
                global_features=event2_global_features,
                global_scale=0.12,
                standardize=True,
                center=center,
                scale=scale,
            )


    truth_features, truth_signs, _, severity = fill_truth_maps(
        len(chunks),
        intervals,
        [event1_features, event2_truth_features],
        [None, None],
        [cfg.semireal_event1_severity, cfg.semireal_event2_severity],
    )

    return stream('gas_sensor16_balanced_twoevent', chunks, [onset1, onset2], truth_features)


def build_synthetic_scored_suite(seed: int = 42, cfg = CFG):
    return [
        build_icd3_local_mean_twoevent(seed=seed, cfg=cfg),
        build_icd3_local_cov_twoevent(seed=seed + 1, cfg=cfg),
        build_synth_highdim_sparse_twoevent(seed=seed + 2, cfg=cfg),
        build_synth_dependency_only_twoevent(seed=seed + 20, cfg=cfg),
        build_synth_cluster_local_corr_twoevent(seed=seed + 21, cfg=cfg),
        build_synth_small_cluster_imbalance_twoevent(seed=seed + 3, cfg=cfg),
        build_synth_recurrent_local_twoevent(seed=seed + 4, cfg=cfg),
        build_synth_mixed_local_global_twoevent(seed=seed + 5, cfg=cfg),
        build_synth_heavytail_local_twoevent(seed=seed + 6, cfg=cfg),
        build_hyperplane_gradual_twoevent(seed=seed + 7, cfg=cfg),
    ]


AIRQUALITY_INPUT_COLUMNS = (
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
)

AIRQUALITY_SCENARIO_NAME = "airquality_sensor_localized_twoevent"


def read_airquality_csv(path):
    attempts = (
        {"sep": ";", "decimal": ",", "engine": "python"},
        {"sep": ";", "decimal": ".", "engine": "python"},
        {"sep": ",", "decimal": ".", "engine": "python"},
        {"sep": ",", "decimal": ",", "engine": "python"},
    )
    best_frame = None
    best_hits = -1
    last_error = None

    for options in attempts:
        try:
            frame = pd.read_csv(
                path,
                header=0,
                on_bad_lines="skip",
                **options,
            )
            frame = frame.dropna(axis=1, how="all")
            frame.columns = [str(column).strip() for column in frame.columns]
            hits = sum(
                column in frame.columns
                for column in AIRQUALITY_INPUT_COLUMNS
            )
            if frame.shape[1] == 1 and ";" in str(frame.columns[0]):
                continue
            if hits > best_hits:
                best_frame = frame
                best_hits = hits
        except Exception as error:
            last_error = error

    if best_frame is None:
        raise RuntimeError(
            f"Could not parse Air Quality data: {last_error}"
        )
    if best_hits == 0:
        raise RuntimeError(
            "Air Quality input columns were not found. "
            f"Parsed columns: {list(best_frame.columns)[:20]}"
        )
    return best_frame


@lru_cache(maxsize=1)
def load_air(path):

    frame = read_airquality_csv(path)
    missing = [
        column for column in AIRQUALITY_INPUT_COLUMNS
        if column not in frame.columns
    ]
    if missing:
        raise RuntimeError(
            f"Air Quality input columns are missing: {missing}"
        )

    data = frame[list(AIRQUALITY_INPUT_COLUMNS)].copy()
    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column]
            .astype(str)
            .str.replace(",", ".", regex=False),
            errors="coerce",
        )

    data = data.replace(-200, np.nan)
    data = data.loc[~data.isna().all(axis=1)].copy()

    minimum_observations = max(10, int(0.70 * len(data)))
    data = data.dropna(axis=1, thresh=minimum_observations)
    data = data.interpolate(
        limit_direction="both"
    ).ffill().bfill()

    data = data.loc[:, data.nunique(dropna=True) > 1]

    if data.shape[1] < 3:
        raise RuntimeError(
            f"Air Quality input matrix is too small: {data.shape}"
        )
    values = data.to_numpy(dtype=float)
    return values


@lru_cache(maxsize=1)
def load_gas(path):
    df = pd.read_csv(path, header=None)
    return df.iloc[:, :-1].to_numpy(float), df.iloc[:, -1].to_numpy(int)


def development(seed, data=None):
    yield from build_synthetic_scored_suite(seed)
    if data is None:
        return
    yield build_gas_sensor16_balanced_twoevent(data / "GasSensorArray.csv", seed+100)
    yield _build_semireal_twoevent(AIRQUALITY_SCENARIO_NAME, load_air(data / "AirQualityUCI.csv"),
        CFG, seed+531, 300, 15, 24, 30, weak_global_second=True)
