from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional
from copy import deepcopy
import math
import json
import os
import logging
import time

import numpy as np


log = logging.getLogger(__name__)


@dataclass
class ServiceStructureConfig:

    enabled: bool = False
    auto_cluster: bool = True
    q_min: int = 2
    q_max_mode: str = "sqrt_n"
    q_fixed: Optional[int] = None


    q_search_mode: str = "full"
    q_search_jobs: int = 1
    top_m_hubs: int = 3
    graph_k_neighbors: int = 2
    infeasible_penalty: float = 1e6
    epsilon: float = 1e-6
    random_seed: int = 42
    max_kmedoids_iter: int = 50


    alpha_uav: float = 1.0
    alpha_ugv: float = 1.0
    alpha_time: float = 1.0
    alpha_weight: float = 1.0
    alpha_open: float = 1.0


    lambda_space: float = 1.0
    lambda_release: float = 1.0
    lambda_due: float = 1.0
    lambda_weight: float = 1.0
    lambda_hubpref: float = 1.0


    omega_compactness: float = 1.0
    omega_separation: float = 1.0
    omega_hub_purity: float = 1.0
    omega_risk: float = 1.0
    omega_fragmentation: float = 0.5


    djh_norm_scope: str = "joint"


    init_dynamic_hub_selection: bool = False
    init_service_weight: float = 0.5
    init_coverage_weight: float = 0.5
    init_marginal_cost_weight: float = 0.25


@dataclass
class ServiceCluster:

    id: int
    customers: list[int]
    medoid: int
    size: int
    total_weight: float
    spatial_center: tuple[float, float]
    rel_center: float
    due_center: float
    hub_pref: dict[int, float]
    preferred_hub: int
    service_radius: float
    time_risk: float
    capacity_risk: float


@dataclass
class ServiceStructure:


    customer_ids: list[int]
    hub_ids: list[int]
    customer_id_to_idx: dict[int, int]
    idx_to_customer_id: dict[int, int]
    hub_id_to_idx: dict[int, int]
    idx_to_hub_id: dict[int, int]


    D_jh: np.ndarray
    D_cust: np.ndarray
    hub_pref: np.ndarray
    top_hubs: dict[int, list[int]]


    cluster_id_of_customer: dict[int, int]
    clusters: list[ServiceCluster]
    cluster_graph: dict[int, list[int]]


    selected_q: int
    score_by_q: dict[int, float]
    diagnostics: dict[str, Any]
    config: Optional[ServiceStructureConfig] = None


def shuffle_service_structure_customer_labels(
    ss,
    seed,
):

    customer_ids = [int(j) for j in ss.customer_ids]
    hub_ids = [int(h) for h in ss.hub_ids]
    rng = np.random.default_rng(int(seed))

    def _derangement(items):
        if len(items) <= 1:
            return items[:]
        for _ in range(1000):
            candidate = [int(item) for item in rng.permutation(items)]
            if all(source != target for source, target in zip(items, candidate)):
                return candidate
        return items[1:] + items[:1]


    shuffled_ids = _derangement(customer_ids)
    shuffled_hubs = _derangement(hub_ids)
    permutation = dict(zip(customer_ids, shuffled_ids))
    hub_permutation = dict(zip(hub_ids, shuffled_hubs))

    if len(set(permutation.values())) != len(customer_ids):
        raise RuntimeError("service-structure shuffle did not produce a bijection")

    shuffled = deepcopy(ss)
    source_idx = np.array([ss.customer_id_to_idx[j] for j in customer_ids], dtype=int)
    target_idx = np.array(
        [ss.customer_id_to_idx[permutation[j]] for j in customer_ids], dtype=int
    )

    source_h_idx = np.array([ss.hub_id_to_idx[h] for h in hub_ids], dtype=int)
    target_h_idx = np.array(
        [ss.hub_id_to_idx[hub_permutation[h]] for h in hub_ids], dtype=int
    )


    shuffled.D_jh[np.ix_(target_idx, target_h_idx)] = ss.D_jh[
        np.ix_(source_idx, source_h_idx)
    ]
    shuffled.hub_pref[np.ix_(target_idx, target_h_idx)] = ss.hub_pref[
        np.ix_(source_idx, source_h_idx)
    ]
    shuffled.D_cust[np.ix_(target_idx, target_idx)] = ss.D_cust[
        np.ix_(source_idx, source_idx)
    ]
    shuffled.top_hubs = {
        permutation[source]: [hub_permutation[int(h)] for h in ss.top_hubs.get(source, [])]
        for source in customer_ids
    }

    shuffled_clusters = []
    for cluster in ss.clusters:
        clone = deepcopy(cluster)
        clone.customers = [permutation[int(j)] for j in cluster.customers]
        clone.medoid = permutation[int(cluster.medoid)]
        clone.hub_pref = {
            hub_permutation[int(h)]: float(value)
            for h, value in cluster.hub_pref.items()
        }
        clone.preferred_hub = (
            hub_permutation[int(cluster.preferred_hub)]
            if int(cluster.preferred_hub) in hub_permutation else -1
        )


        shuffled_clusters.append(clone)
    shuffled.clusters = shuffled_clusters
    shuffled.cluster_id_of_customer = {
        int(j): int(cluster.id)
        for cluster in shuffled_clusters
        for j in cluster.customers
    }

    assigned = set(shuffled.cluster_id_of_customer)
    if assigned != set(customer_ids):
        raise RuntimeError("shuffled clusters do not cover each customer exactly once")

    shuffled.diagnostics = deepcopy(ss.diagnostics)
    shuffled.diagnostics["shuffle_control"] = {
        "enabled": True,
        "seed": int(seed),
        "customer_permutation": {str(k): int(v) for k, v in permutation.items()},
        "hub_permutation": {str(k): int(v) for k, v in hub_permutation.items()},
    }
    return shuffled, permutation


def _get_hub_customer_time_matrix(tt, n_hub, n_cust):

    return np.array(tt.t_hj_K, dtype=float)


def _get_hub_uav_time_vector(tt, n_hub):

    return np.array(tt.t_hD, dtype=float)


def _minmax_norm(arr, eps = 1e-12,
                 mask_finite = None,
                 scope = "joint"):

    if scope == "joint":
        if mask_finite is None:
            finite_vals = arr[np.isfinite(arr)]
        else:
            finite_vals = arr[mask_finite & np.isfinite(arr)]
        if finite_vals.size == 0:
            return np.zeros_like(arr)
        lo, hi = float(finite_vals.min()), float(finite_vals.max())
        if hi - lo < eps:
            return np.zeros_like(arr)
        out = (arr - lo) / (hi - lo + eps)
        out = np.clip(out, 0.0, 1.0)
        return out

    elif scope == "per_row":

        if arr.ndim != 2:

            return _minmax_norm(arr, eps=eps, mask_finite=mask_finite, scope="joint")
        out = np.zeros_like(arr, dtype=float)
        n_rows = arr.shape[0]
        for j in range(n_rows):
            row = arr[j]
            if mask_finite is None:
                mask_j = np.isfinite(row)
            else:
                mask_j = mask_finite[j] & np.isfinite(row)
            if not mask_j.any():

                out[j, :] = 0.0
                continue
            row_min = float(row[mask_j].min())
            row_max = float(row[mask_j].max())
            if row_max - row_min < eps:

                out[j, :] = 0.0
                continue
            normed = (row - row_min) / (row_max - row_min + eps)

            out[j, :] = np.clip(normed, 0.0, 1.0)
        return out

    else:
        raise ValueError(f"_minmax_norm: unknown scope '{scope}'")


def _component_stats(arr,
                     mask = None):

    if mask is not None:
        vals = arr[mask & np.isfinite(arr)]
    else:
        vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "count": 0}
    return {
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "count": int(vals.size),
    }


def _build_D_jh(data, tt,
                cfg,
                customer_ids, hub_ids,
                cust_id_to_idx, hub_id_to_idx
                ):

    n_cust = len(customer_ids)
    n_hub = len(hub_ids)
    eps = cfg.epsilon
    inf_pen = cfg.infeasible_penalty

    t_hD = _get_hub_uav_time_vector(tt, n_hub)
    t_hj = _get_hub_customer_time_matrix(tt, n_hub, n_cust)


    uav_effort = (2.0 * data.cost_D_trav * t_hD)[np.newaxis, :]
    uav_effort = np.broadcast_to(uav_effort, (n_cust, n_hub)).astype(float)


    ugv_effort = 2.0 * data.cost_K_trav * t_hj.T


    t_rel = np.array([data.customers[customer_ids[i]].t_rel for i in range(n_cust)])
    t_due = np.array([data.customers[customer_ids[i]].t_due for i in range(n_cust)])
    weights = np.array([data.customers[customer_ids[i]].weight for i in range(n_cust)])

    slack = (t_due[:, np.newaxis]
             - t_rel[:, np.newaxis]
             - t_hD[np.newaxis, :]
             - t_hj.T)

    time_risk = np.where(slack > 0, 1.0 / (slack + eps), np.inf)


    w_risk = (weights / data.l_K)[:, np.newaxis]
    w_risk = np.broadcast_to(w_risk, (n_cust, n_hub)).astype(float)


    ugv_batt_ok = (2.0 * t_hj.T) <= data.e_K + 1e-9
    uav_batt_ok = (2.0 * t_hD)[np.newaxis, :] <= data.e_D + 1e-9
    uav_batt_ok = np.broadcast_to(uav_batt_ok, (n_cust, n_hub))
    time_ok = slack > 0

    feasibility_mask = ugv_batt_ok & uav_batt_ok & time_ok
    feasible_count_per_hub = feasibility_mask.sum(axis=0)
    feasible_count_per_hub = np.maximum(feasible_count_per_hub, 1)
    open_share = (data.cost_H + data.cost_K_inv) / feasible_count_per_hub
    open_share_mat = np.broadcast_to(open_share[np.newaxis, :], (n_cust, n_hub)).astype(float)


    diag = {
        "raw_components": {
            "uav_effort": _component_stats(uav_effort),
            "ugv_effort": _component_stats(ugv_effort),
            "time_risk": _component_stats(np.where(feasibility_mask, time_risk, np.nan)),
            "weight_risk": _component_stats(w_risk),
            "open_share": _component_stats(open_share_mat),
        },
        "feasibility_mask_density": float(feasibility_mask.mean()),
        "feasible_count_per_hub": feasible_count_per_hub.tolist(),
    }


    norm_scope = getattr(cfg, "djh_norm_scope", "joint")
    n_uav = _minmax_norm(uav_effort, eps, scope=norm_scope)
    n_ugv = _minmax_norm(ugv_effort, eps, scope=norm_scope)

    n_time = _minmax_norm(np.where(feasibility_mask, time_risk, np.nan), eps,
                          mask_finite=feasibility_mask, scope=norm_scope)
    n_w = _minmax_norm(w_risk, eps, scope=norm_scope)
    n_open = _minmax_norm(open_share_mat, eps, scope=norm_scope)

    D = (cfg.alpha_uav * n_uav
         + cfg.alpha_ugv * n_ugv
         + cfg.alpha_time * n_time
         + cfg.alpha_weight * n_w
         + cfg.alpha_open * n_open)


    D = D + np.where(feasibility_mask, 0.0, inf_pen)

    diag["normalized_components"] = {
        "uav_effort": _component_stats(n_uav),
        "ugv_effort": _component_stats(n_ugv),
        "time_risk": _component_stats(np.where(feasibility_mask, n_time, np.nan),
                                       mask=feasibility_mask),
        "weight_risk": _component_stats(n_w),
        "open_share": _component_stats(n_open),
    }
    diag["djh_norm_scope"] = norm_scope
    diag["D_jh_stats"] = _component_stats(D, mask=feasibility_mask)
    return D, feasibility_mask, slack, diag


def _build_hub_preference(D_jh, feasibility_mask,
                          cfg
                          ):

    n_cust, n_hub = D_jh.shape


    D_eff = np.where(feasibility_mask, D_jh, np.inf)


    order = np.argsort(D_eff, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(n_cust)[:, np.newaxis]
    rank[rows, order] = np.arange(n_hub)[np.newaxis, :]


    raw = np.where(feasibility_mask, 1.0 / (rank.astype(float) + 1.0), 0.0)


    Z = raw.sum(axis=1, keepdims=True)
    Z_safe = np.where(Z <= 0, 1.0, Z)
    hub_pref = raw / Z_safe

    all_zero = (Z <= 0).flatten()
    hub_pref[all_zero] = 0.0

    diag = {
        "strategy": "per_customer_rank_inverse",
        "row_sum_min": float(hub_pref.sum(axis=1).min()),
        "row_sum_max": float(hub_pref.sum(axis=1).max()),
        "max_pref_per_row_mean": float(hub_pref.max(axis=1).mean()),
        "n_rows_all_infeasible": int(all_zero.sum()),
        "feasible_count_per_row_min": int(feasibility_mask.sum(axis=1).min()),
        "feasible_count_per_row_max": int(feasibility_mask.sum(axis=1).max()),
    }
    return hub_pref, diag


def _build_D_cust(data,
                  customer_ids,
                  hub_pref,
                  cfg):

    n = len(customer_ids)
    coords = np.array([data.customers[c].coord for c in customer_ids])
    t_rel = np.array([data.customers[c].t_rel for c in customer_ids])
    t_due = np.array([data.customers[c].t_due for c in customer_ids])
    weights = np.array([data.customers[c].weight for c in customer_ids])


    from scipy.spatial.distance import cdist


    d_space = cdist(coords, coords, metric="euclidean")


    d_rel = cdist(t_rel[:, None], t_rel[:, None], metric="cityblock")
    d_due = cdist(t_due[:, None], t_due[:, None], metric="cityblock")
    d_w = cdist(weights[:, None], weights[:, None], metric="cityblock")


    d_pref = cdist(hub_pref, hub_pref, metric="cityblock")


    diag = {
        "raw_components": {
            "space": _component_stats(d_space),
            "release": _component_stats(d_rel),
            "due": _component_stats(d_due),
            "weight": _component_stats(d_w),
            "hubpref_L1": _component_stats(d_pref),
        }
    }
    n_space = _minmax_norm(d_space, cfg.epsilon)
    n_rel = _minmax_norm(d_rel, cfg.epsilon)
    n_due = _minmax_norm(d_due, cfg.epsilon)
    n_w = _minmax_norm(d_w, cfg.epsilon)
    n_pref = _minmax_norm(d_pref, cfg.epsilon)

    D = (cfg.lambda_space * n_space
         + cfg.lambda_release * n_rel
         + cfg.lambda_due * n_due
         + cfg.lambda_weight * n_w
         + cfg.lambda_hubpref * n_pref)

    D = 0.5 * (D + D.T)

    np.fill_diagonal(D, 0.0)
    diag["D_cust_stats"] = _component_stats(D)
    return D, diag


def _kmedoids_pam_like(D, q, max_iter,
                       rng):

    n = D.shape[0]
    if q >= n:

        return np.arange(n), list(range(n))
    if q <= 1:

        sums = D.sum(axis=1)
        m = int(np.argmin(sums))
        return np.zeros(n, dtype=int), [m]


    sums = D.sum(axis=1)
    first = int(np.argmin(sums))
    medoids = [first]
    for _ in range(q - 1):

        dist_to_nearest = D[:, medoids].min(axis=1)

        dist_to_nearest[medoids] = -np.inf

        nxt = int(np.argmax(dist_to_nearest))
        medoids.append(nxt)

    medoids = sorted(medoids)
    labels = np.zeros(n, dtype=int)

    for _it in range(max_iter):

        dist_to_medoids = D[:, medoids]
        labels = np.argmin(dist_to_medoids, axis=1)


        new_medoids = []
        changed = False
        for r in range(q):
            members = np.where(labels == r)[0]
            if len(members) == 0:

                new_medoids.append(medoids[r])
                continue

            sub = D[np.ix_(members, members)]
            sums_in = sub.sum(axis=1)
            best_idx_in_members = int(np.argmin(sums_in))
            new_m = int(members[best_idx_in_members])
            if new_m != medoids[r]:
                changed = True
            new_medoids.append(new_m)
        new_medoids = sorted(new_medoids)
        if not changed:
            medoids = new_medoids
            break
        medoids = new_medoids


    dist_to_medoids = D[:, medoids]
    labels = np.argmin(dist_to_medoids, axis=1)
    return labels, list(medoids)


def _compute_sss(labels, medoids,
                 D_cust, hub_pref,
                 data,
                 customer_ids, hub_ids,
                 feasibility_mask,
                 slack,
                 cfg
                 ):

    n = D_cust.shape[0]
    q = len(medoids)
    eps = cfg.epsilon


    Dmax = float(D_cust.max()) if D_cust.size > 0 else 0.0
    if Dmax <= eps:
        comp = 1.0
    else:
        dist_to_medoid = np.array([D_cust[i, medoids[labels[i]]] / Dmax
                                    for i in range(n)])
        comp = 1.0 - float(dist_to_medoid.mean())
    comp = max(0.0, min(1.0, comp))


    if q <= 1:
        sep = 0.0
    else:
        Dm = D_cust[np.ix_(medoids, medoids)]
        mask = ~np.eye(q, dtype=bool)
        if Dmax <= eps:
            sep = 0.0
        else:
            sep = float(Dm[mask].mean()) / Dmax
    sep = max(0.0, min(1.0, sep))


    purs = []
    for r in range(q):
        members = np.where(labels == r)[0]
        if len(members) == 0:
            continue
        P_r = hub_pref[members].mean(axis=0)
        purs.append(float(P_r.max()))
    hub_pur = float(np.mean(purs)) if purs else 0.0


    raw_time_risks = []
    cap_risks = []
    cluster_h_stars = []
    for r in range(q):
        members = np.where(labels == r)[0]
        if len(members) == 0:
            raw_time_risks.append(0.0)
            cap_risks.append(0.0)
            cluster_h_stars.append(-1)
            continue

        P_r = hub_pref[members].mean(axis=0)
        cluster_feas_per_hub = feasibility_mask[members, :].any(axis=0)
        order = np.argsort(-P_r)
        h_star = -1
        for h in order:
            if cluster_feas_per_hub[int(h)]:
                h_star = int(h)
                break
        cluster_h_stars.append(h_star)

        if h_star >= 0:
            s_vals = slack[members, h_star]
            pos = s_vals > 0
            if pos.any():
                tr = float(np.mean(1.0 / (s_vals[pos] + eps)))

                if (~pos).any():
                    tr = tr + float((~pos).sum()) / max(1, len(s_vals))
            else:
                tr = 1.0 / eps
        else:
            tr = 1.0 / eps
        raw_time_risks.append(tr)


        total_w = sum(data.customers[customer_ids[i]].weight for i in members)
        cap_risks.append(max(0.0, total_w / data.l_K - 1.0))


    if raw_time_risks:
        arr = np.array(raw_time_risks, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            lo, hi = float(finite.min()), float(finite.max())
            if hi - lo < eps:
                norm_time_risks = np.zeros_like(arr)
            else:
                norm_time_risks = np.clip((arr - lo) / (hi - lo + eps), 0.0, 1.0)
        else:
            norm_time_risks = np.zeros_like(arr)
    else:
        norm_time_risks = np.array([])

    if len(norm_time_risks) > 0:
        risk_per_cluster = [float(nt + cr) for nt, cr in zip(norm_time_risks, cap_risks)]
        risk = float(np.mean(risk_per_cluster))
    else:
        risk = 0.0


    size_pen = q / max(1, n)

    sss = (cfg.omega_compactness * comp
           + cfg.omega_separation * sep
           + cfg.omega_hub_purity * hub_pur
           - cfg.omega_risk * risk
           - cfg.omega_fragmentation * size_pen)
    return sss, {
        "Comp": comp,
        "Sep": sep,
        "HubPur": hub_pur,
        "Risk": risk,
        "SizePen": size_pen,
        "TimeRisk_raw_per_cluster": [float(x) for x in raw_time_risks],
        "TimeRisk_norm_per_cluster": [float(x) for x in norm_time_risks],
        "CapRisk_per_cluster": [float(x) for x in cap_risks],
        "cluster_h_stars": cluster_h_stars,
    }


def _build_top_hubs(hub_pref, hub_ids,
                    cust_ids, top_m
                    ):
    out = {}
    n_cust, n_hub = hub_pref.shape
    m = min(top_m, n_hub)

    order = np.argsort(-hub_pref, axis=1)
    for i in range(n_cust):
        out[cust_ids[i]] = [hub_ids[int(order[i, k])] for k in range(m)]
    return out


def _build_cluster_objects(labels, medoids,
                           D_cust, hub_pref,
                           data,
                           customer_ids, hub_ids,
                           feasibility_mask,
                           slack,
                           cfg
                           ):

    clusters = []
    q = len(medoids)
    eps = cfg.epsilon
    for r in range(q):
        member_idx = np.where(labels == r)[0]
        if len(member_idx) == 0:
            continue
        member_cids = [customer_ids[int(i)] for i in member_idx]
        medoid_cid = customer_ids[int(medoids[r])]


        P_r = hub_pref[member_idx].mean(axis=0)
        hub_pref_dict = {hub_ids[h]: float(P_r[h]) for h in range(len(hub_ids))}


        cluster_feas_per_hub = feasibility_mask[member_idx, :].any(axis=0)
        order = np.argsort(-P_r)
        preferred = -1
        preferred_idx = -1
        for h in order:
            if cluster_feas_per_hub[int(h)]:
                preferred = hub_ids[int(h)]
                preferred_idx = int(h)
                break

        coords = np.array([data.customers[c].coord for c in member_cids])
        rels = np.array([data.customers[c].t_rel for c in member_cids])
        dues = np.array([data.customers[c].t_due for c in member_cids])
        ws = np.array([data.customers[c].weight for c in member_cids])


        srad = float(D_cust[member_idx, medoids[r]].max()) if len(member_idx) > 0 else 0.0


        if preferred_idx >= 0:
            s_vals = slack[member_idx, preferred_idx]
            pos = s_vals > 0
            if pos.any():
                time_risk = float(np.mean(1.0 / (s_vals[pos] + eps)))
                if (~pos).any():
                    time_risk = time_risk + float((~pos).sum()) / max(1, len(s_vals))
            else:
                time_risk = 1.0 / eps
        else:
            time_risk = 1.0 / eps


        total_w = float(ws.sum())
        cap_risk = max(0.0, total_w / data.l_K - 1.0)

        clusters.append(ServiceCluster(
            id=r,
            customers=member_cids,
            medoid=medoid_cid,
            size=len(member_cids),
            total_weight=total_w,
            spatial_center=(float(coords[:, 0].mean()), float(coords[:, 1].mean())),
            rel_center=float(rels.mean()),
            due_center=float(dues.mean()),
            hub_pref=hub_pref_dict,
            preferred_hub=preferred,
            service_radius=srad,
            time_risk=time_risk,
            capacity_risk=cap_risk,
        ))
    return clusters


def _build_cluster_graph(clusters, D_cust,
                         cust_id_to_idx,
                         k_neighbors):

    q = len(clusters)
    if q <= 1:
        return ({c.id: [] for c in clusters}, [])


    m_idx = np.array([cust_id_to_idx[c.medoid] for c in clusters])
    Dm = D_cust[np.ix_(m_idx, m_idx)]

    graph = {c.id: [] for c in clusters}
    k = min(k_neighbors, q - 1)
    for r in range(q):

        dists = Dm[r].copy()
        dists[r] = np.inf
        nearest = np.argsort(dists)[:k]
        for s in nearest:
            sid = clusters[int(s)].id
            if sid not in graph[clusters[r].id]:
                graph[clusters[r].id].append(sid)


    for c in clusters:
        rid = c.id
        for sid in list(graph[rid]):
            if rid not in graph[sid]:
                graph[sid].append(rid)


    seen = set()
    edges = []
    cid_to_idx = {c.id: i for i, c in enumerate(clusters)}
    for rid, nbrs in graph.items():
        for sid in nbrs:
            key = (min(rid, sid), max(rid, sid))
            if key in seen:
                continue
            seen.add(key)
            r_i = cid_to_idx[key[0]]
            s_i = cid_to_idx[key[1]]
            edges.append((key[0], key[1], float(Dm[r_i, s_i])))
    return graph, edges


def _golden_section_q(lo, hi, eval_q):

    a, b = int(lo), int(hi)
    eval_q(a)
    eval_q(b)
    guard = 0
    while b - a > 2 and guard < 64:
        guard += 1
        m1 = a + (b - a) // 3
        m2 = b - (b - a) // 3
        if m1 == a:
            m1 = a + 1
        if m2 == b:
            m2 = b - 1
        if m1 >= m2:
            break
        f1, f2 = eval_q(m1), eval_q(m2)
        if f1 < f2:
            a = m1
        else:
            b = m2
    for q in range(a, b + 1):
        eval_q(q)


def _coarse_to_fine_q(lo, hi, eval_batch, score_by_q,
                      rounds = 3, k = 7):

    a, b = int(lo), int(hi)
    for _ in range(max(1, rounds)):
        if b - a <= 2:
            break
        grid = sorted(set(
            int(round(a + i * (b - a) / (k - 1))) for i in range(k)))
        eval_batch(grid)
        best = max(grid, key=lambda q: score_by_q.get(q, -1e18))
        idx = grid.index(best)
        a = grid[max(0, idx - 1)]
        b = grid[min(len(grid) - 1, idx + 1)]
    eval_batch(range(a, b + 1))


def build_service_structure(data, tt,
                            cfg):

    t0 = time.time()
    rng = np.random.default_rng(cfg.random_seed)

    customer_ids = list(data.J)
    hub_ids = list(data.H)
    n_cust = len(customer_ids)
    n_hub = len(hub_ids)

    cust_id_to_idx = {c: i for i, c in enumerate(customer_ids)}
    idx_to_cust_id = {i: c for c, i in cust_id_to_idx.items()}
    hub_id_to_idx = {h: i for i, h in enumerate(hub_ids)}
    idx_to_hub_id = {i: h for h, i in hub_id_to_idx.items()}

    if n_cust < 2:
        raise ValueError(f"S-alns requires n_customers >= 2, got {n_cust}")


    D_jh, feas_mask, slack, diag_A = _build_D_jh(
        data, tt, cfg, customer_ids, hub_ids, cust_id_to_idx, hub_id_to_idx
    )


    hub_pref, diag_B = _build_hub_preference(D_jh, feas_mask, cfg)


    D_cust, diag_C = _build_D_cust(data, customer_ids, hub_pref, cfg)


    top_hubs = _build_top_hubs(hub_pref, hub_ids, customer_ids, cfg.top_m_hubs)


    if cfg.auto_cluster:
        q_min = max(2, cfg.q_min)
        if cfg.q_max_mode == "sqrt_n":
            q_max = int(math.ceil(math.sqrt(n_cust)))
        elif cfg.q_max_mode == "fixed" and cfg.q_fixed is not None:
            q_max = int(cfg.q_fixed)
        else:
            q_max = int(math.ceil(math.sqrt(n_cust)))
        q_max = max(q_min, min(q_max, n_cust))
        candidates = list(range(q_min, q_max + 1))
    else:

        qf = cfg.q_fixed if cfg.q_fixed is not None else max(2, int(math.ceil(math.sqrt(n_cust))))
        qf = max(2, min(qf, n_cust))
        candidates = [qf]

    if not candidates:
        candidates = [min(2, n_cust)]

    score_by_q = {}
    cached = {}
    base_seed = int(cfg.random_seed)

    def _eval_q(q):

        if q in score_by_q:
            return score_by_q[q]
        q_rng = np.random.default_rng(base_seed + 100_003 + q)
        labels_q, medoids_q = _kmedoids_pam_like(
            D_cust, q, cfg.max_kmedoids_iter, q_rng)
        sss_q, breakdown_q = _compute_sss(
            labels_q, medoids_q, D_cust, hub_pref,
            data, customer_ids, hub_ids, feas_mask, slack, cfg)
        score_by_q[q] = float(sss_q)
        cached[q] = (labels_q, medoids_q, breakdown_q)
        return float(sss_q)

    n_jobs = max(1, int(getattr(cfg, "q_search_jobs", 1) or 1))

    def _eval_batch(qs):
        todo = [q for q in dict.fromkeys(int(x) for x in qs)
                if 1 <= q <= n_cust and q not in score_by_q]
        if not todo:
            return
        if n_jobs > 1 and len(todo) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(n_jobs, len(todo))) as ex:
                list(ex.map(_eval_q, todo))
        else:
            for q in todo:
                _eval_q(q)

    mode = getattr(cfg, "q_search_mode", "full") or "full"
    if len(candidates) == 1:
        _eval_batch(candidates)
    elif mode == "golden":
        _golden_section_q(candidates[0], candidates[-1], _eval_q)
    elif mode == "coarse2fine":
        _coarse_to_fine_q(candidates[0], candidates[-1], _eval_batch, score_by_q)
    else:
        _eval_batch(candidates)

    log.info(f"S-alns q-search[{mode}, jobs={n_jobs}]: evaluated {len(score_by_q)}"
             f"/{len(candidates)} candidate q in [{candidates[0]},{candidates[-1]}]")


    selected_q = max(score_by_q.keys(), key=lambda k: score_by_q[k])
    labels, medoids, score_breakdown = cached[selected_q]


    clusters = _build_cluster_objects(
        labels, medoids, D_cust, hub_pref,
        data, customer_ids, hub_ids, feas_mask, slack, cfg
    )


    cluster_id_of_customer = {}
    for c in clusters:
        for j in c.customers:
            cluster_id_of_customer[j] = c.id


    graph, edges = _build_cluster_graph(
        clusters, D_cust, cust_id_to_idx, cfg.graph_k_neighbors
    )

    runtime_sec = time.time() - t0

    diagnostics = {
        "D_jh": diag_A,
        "hub_pref": diag_B,
        "D_cust": diag_C,
        "sss_breakdown_selected_q": score_breakdown,
        "candidates": candidates,
        "cluster_edges": [{"r": r, "s": s, "distance": d} for (r, s, d) in edges],
        "runtime_sec": runtime_sec,
    }

    ss = ServiceStructure(
        customer_ids=customer_ids,
        hub_ids=hub_ids,
        customer_id_to_idx=cust_id_to_idx,
        idx_to_customer_id=idx_to_cust_id,
        hub_id_to_idx=hub_id_to_idx,
        idx_to_hub_id=idx_to_hub_id,
        D_jh=D_jh,
        D_cust=D_cust,
        hub_pref=hub_pref,
        top_hubs=top_hubs,
        cluster_id_of_customer=cluster_id_of_customer,
        clusters=clusters,
        cluster_graph=graph,
        selected_q=selected_q,
        score_by_q=score_by_q,
        diagnostics=diagnostics,
        config=deepcopy(cfg),
    )
    log.info(
        f"S-alns: n_cust={n_cust}, n_hub={n_hub}, selected_q={selected_q}, "
        f"n_clusters={len(clusters)}, runtime={runtime_sec:.2f}s"
    )
    return ss


def export_service_structure(ss, out_dir,
                             prefix = "",
                             max_pairwise_n = 600):

    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    p = lambda name: os.path.join(out_dir, f"{prefix}{name}")
    n = ss.D_cust.shape[0]
    emit_pairwise = (n <= max_pairwise_n)

    if emit_pairwise:

        rows_jh = [{"customer_id": cid, "hub_id": hid,
                    "D_jh": float(ss.D_jh[j_idx, h_idx])}
                   for j_idx, cid in enumerate(ss.customer_ids)
                   for h_idx, hid in enumerate(ss.hub_ids)]
        pd.DataFrame(rows_jh).to_csv(p("service_customer_hub_distance.csv"), index=False)


        iu, ju = np.triu_indices(n)
        cid_arr = np.asarray(ss.customer_ids)
        pd.DataFrame({
            "customer_i": cid_arr[iu],
            "customer_j": cid_arr[ju],
            "D_cust": ss.D_cust[iu, ju].astype(float),
        }).to_csv(p("service_customer_distance.csv"), index=False)


        rows_hp = [{"customer_id": cid, "hub_id": hid,
                    "preference": float(ss.hub_pref[j_idx, h_idx])}
                   for j_idx, cid in enumerate(ss.customer_ids)
                   for h_idx, hid in enumerate(ss.hub_ids)]
        pd.DataFrame(rows_hp).to_csv(p("hub_preference.csv"), index=False)
    else:
        log.warning(
            f"export_service_structure: n_cust={n} > max_pairwise_n={max_pairwise_n}; "
            f"skipping pairwise CSVs (customer_distance / customer_hub_distance / hub_preference). "
            f"Cluster-level files are still written."
        )


    rows_cl = []
    for c in ss.clusters:
        rows_cl.append({
            "cluster_id": c.id,
            "size": c.size,
            "medoid_customer_id": c.medoid,
            "preferred_hub_id": c.preferred_hub,
            "total_weight": c.total_weight,
            "spatial_center_x": c.spatial_center[0],
            "spatial_center_y": c.spatial_center[1],
            "rel_center": c.rel_center,
            "due_center": c.due_center,
            "service_radius": c.service_radius,
            "time_risk": c.time_risk,
            "capacity_risk": c.capacity_risk,
            "customers": ",".join(str(x) for x in c.customers),
        })
    pd.DataFrame(rows_cl).to_csv(p("service_clusters.csv"), index=False)


    edges_info = ss.diagnostics.get("cluster_edges", [])
    pd.DataFrame(edges_info).to_csv(p("service_cluster_edges.csv"), index=False)


    rows_sq = [{"q": q, "score": v} for q, v in sorted(ss.score_by_q.items())]
    pd.DataFrame(rows_sq).to_csv(p("service_score_by_q.csv"), index=False)


    summary = {
        "selected_q": ss.selected_q,
        "n_clusters": len(ss.clusters),
        "n_customers": len(ss.customer_ids),
        "n_hubs": len(ss.hub_ids),
        "cluster_sizes": [c.size for c in ss.clusters],
        "preferred_hubs": [c.preferred_hub for c in ss.clusters],
        "score_by_q": {str(k): float(v) for k, v in ss.score_by_q.items()},
        "sss_breakdown_selected_q":
            ss.diagnostics.get("sss_breakdown_selected_q", {}),
        "runtime_sec": ss.diagnostics.get("runtime_sec", 0.0),
        "diagnostics": {
            "D_jh_raw_components": ss.diagnostics["D_jh"]["raw_components"],
            "D_jh_normalized_components":
                ss.diagnostics["D_jh"]["normalized_components"],
            "D_jh_overall": ss.diagnostics["D_jh"]["D_jh_stats"],
            "D_jh_feasibility_mask_density":
                ss.diagnostics["D_jh"]["feasibility_mask_density"],
            "D_jh_feasible_count_per_hub":
                ss.diagnostics["D_jh"]["feasible_count_per_hub"],
            "hub_pref": ss.diagnostics["hub_pref"],
            "D_cust_raw_components":
                ss.diagnostics["D_cust"]["raw_components"],
            "D_cust_overall":
                ss.diagnostics["D_cust"]["D_cust_stats"],
        },
        "cluster_graph": {str(k): v for k, v in ss.cluster_graph.items()},
    }
    with open(p("service_structure_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info(f"S-alns: exported 7 files to {out_dir}")
