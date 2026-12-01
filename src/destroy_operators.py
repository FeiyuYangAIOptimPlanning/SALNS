from __future__ import annotations
import numpy as np

import logging
import math

from .structures import Solution, Atrip, Gtrip, Aroute, Groute
from .timing_subproblem import refresh_all_timing
from .costs import cost


log = logging.getLogger(__name__)


MAX_REMOVE = None
_CAP_RNG = np.random.default_rng(0)


def set_max_remove(cap, seed = None):

    global MAX_REMOVE, _CAP_RNG
    MAX_REMOVE = None if cap is None else int(cap)
    if seed is not None:
        _CAP_RNG = np.random.default_rng(int(seed))
    log.info(f"destroy MAX_REMOVE set to {MAX_REMOVE}")


def _remove_customers_from_sol(sol, customers):

    if MAX_REMOVE is not None and len(customers) > MAX_REMOVE:
        arr = np.array(sorted(customers))
        customers = set(_CAP_RNG.choice(arr, size=MAX_REMOVE, replace=False).tolist())
    for a in list(sol.all_atrips()):
        a.pkgs = [j for j in a.pkgs if j not in customers]
    for g in list(sol.all_gtrips()):
        g.seq = [j for j in g.seq if j not in customers]
    sol.unserved.update(customers)
    sol.clean_empty()
    sol.rebuild_cust_indexes()


def random_removal(sol, data, tt,
                   rng):
    served = [j for j in data.J if j not in sol.unserved]
    if not served:
        return
    j = int(rng.choice(served))
    _remove_customers_from_sol(sol, {j})
    refresh_all_timing(sol, data, tt)


def k_random_removal(sol, data, tt,
                     rng, k = 3):
    served = [j for j in data.J if j not in sol.unserved]
    if not served:
        return
    k_eff = min(k, len(served))
    chosen = set(int(x) for x in rng.choice(served, size=k_eff, replace=False))
    _remove_customers_from_sol(sol, chosen)
    refresh_all_timing(sol, data, tt)


def gtrip_removal(sol, data, tt,
                  rng):
    all_gts = sol.all_gtrips()
    if not all_gts:
        return
    idx = int(rng.integers(0, len(all_gts)))
    gt = all_gts[idx]
    _remove_customers_from_sol(sol, set(gt.seq))
    refresh_all_timing(sol, data, tt)


def atrip_removal(sol, data, tt,
                  rng):
    all_ats = sol.all_atrips()
    if not all_ats:
        return
    idx = int(rng.integers(0, len(all_ats)))
    a = all_ats[idx]
    _remove_customers_from_sol(sol, set(a.pkgs))
    refresh_all_timing(sol, data, tt)


def zone_removal(sol, data, tt,
                 rng, xi = 0.09):
    coords = [data.customers[j].coord for j in data.J]
    xs, ys = zip(*coords)
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    W, H = xmax - xmin, ymax - ymin
    side = math.sqrt(xi)
    w_rect, h_rect = W * side, H * side
    x0 = rng.uniform(xmin, max(xmin, xmax - w_rect))
    y0 = rng.uniform(ymin, max(ymin, ymax - h_rect))
    removed = {j for j in data.J
               if (x0 - 1e-9 <= data.customers[j].coord[0] <= x0 + w_rect + 1e-9
                   and y0 - 1e-9 <= data.customers[j].coord[1] <= y0 + h_rect + 1e-9
                   and j not in sol.unserved)}
    if not removed:
        return
    _remove_customers_from_sol(sol, removed)
    refresh_all_timing(sol, data, tt)


def worst_cost_removal(sol, data, tt,
                       rng):

    from copy import deepcopy
    served = [j for j in data.J if j not in sol.unserved]
    if not served:
        return
    base_cost = cost(sol, data, tt)
    best_j, best_delta = None, -float("inf")

    candidates = served if len(served) <= 30 else \
        [int(x) for x in rng.choice(served, size=30, replace=False)]
    for j in candidates:
        sol_try = deepcopy(sol)
        _remove_customers_from_sol(sol_try, {j})
        refresh_all_timing(sol_try, data, tt)
        d = base_cost - cost(sol_try, data, tt)
        if d > best_delta:
            best_delta = d
            best_j = j
    if best_j is not None:
        _remove_customers_from_sol(sol, {best_j})
        refresh_all_timing(sol, data, tt)


def hub_removal(sol, data, tt,
                rng):
    if not sol.active_hubs:
        return
    h = int(rng.choice(list(sol.active_hubs)))
    customers = {j for j, hh in sol.cust_to_hub.items() if hh == h}
    if not customers:
        return
    _remove_customers_from_sol(sol, customers)
    refresh_all_timing(sol, data, tt)


def shaw_removal(sol, data, tt,
                 rng,
                 beta = (0.4, 0.3, 0.3)):
    served = [j for j in data.J if j not in sol.unserved]
    if len(served) < 2:
        return
    j = int(rng.choice(served))
    b1, b2, b3 = beta
    best_jp, best_sim = None, float("inf")
    for jp in served:
        if jp == j:
            continue
        sim = (b1 * tt.t_jj_K[j][jp]
               + b2 * abs(data.customers[j].t_rel - data.customers[jp].t_rel)
               + b3 * abs(data.customers[j].t_due - data.customers[jp].t_due))
        if sim < best_sim:
            best_sim = sim
            best_jp = jp
    removed = {j}
    if best_jp is not None:
        removed.add(best_jp)
    _remove_customers_from_sol(sol, removed)
    refresh_all_timing(sol, data, tt)


def groute_removal(sol, data, tt,
                   rng):
    if not sol.groutes:
        return
    idx = int(rng.integers(0, len(sol.groutes)))
    gr = sol.groutes[idx]
    customers = set()
    for g in gr.trips:
        customers.update(g.seq)
    if not customers:
        return
    _remove_customers_from_sol(sol, customers)
    refresh_all_timing(sol, data, tt)


DESTROY_OPS = {
    "RR":  random_removal,
    "KRR": k_random_removal,
    "GR":  gtrip_removal,
    "AR":  atrip_removal,
    "ZR":  zone_removal,
    "WCR": worst_cost_removal,
    "HR":  hub_removal,
    "SR":  shaw_removal,
    "GRR": groute_removal,
}
DESTROY_NAMES = list(DESTROY_OPS.keys())


def _served_customers_in_cluster(sol, cluster):

    return {j for j in cluster.customers if j not in sol.unserved}


def cluster_removal(sol, data, tt, rng,
                    service_structure=None, service_cfg=None):

    if service_structure is None or not service_structure.clusters:
        random_removal(sol, data, tt, rng)
        return
    clusters = [c for c in service_structure.clusters
                if _served_customers_in_cluster(sol, c)]
    if not clusters:
        random_removal(sol, data, tt, rng)
        return
    c = clusters[int(rng.integers(0, len(clusters)))]
    victims = _served_customers_in_cluster(sol, c)
    _remove_customers_from_sol(sol, victims)
    refresh_all_timing(sol, data, tt)


def adjacent_cluster_removal(sol, data, tt, rng,
                              service_structure=None, service_cfg=None):

    if service_structure is None or not service_structure.clusters:
        random_removal(sol, data, tt, rng)
        return
    clusters = service_structure.clusters
    if not clusters:
        random_removal(sol, data, tt, rng)
        return
    seed_c = clusters[int(rng.integers(0, len(clusters)))]
    neighbor_ids = list(service_structure.cluster_graph.get(seed_c.id, []))
    target_ids = {seed_c.id, *neighbor_ids}
    victims = set()
    cid_to_c = {c.id: c for c in clusters}
    for cid in target_ids:
        c = cid_to_c.get(cid)
        if c is None:
            continue
        victims |= _served_customers_in_cluster(sol, c)
    if not victims:
        random_removal(sol, data, tt, rng)
        return
    _remove_customers_from_sol(sol, victims)
    refresh_all_timing(sol, data, tt)


def hub_mismatch_cluster_removal(sol, data, tt, rng,
                                  service_structure=None, service_cfg=None):

    if service_structure is None or not service_structure.clusters:
        random_removal(sol, data, tt, rng)
        return
    clusters = service_structure.clusters
    best_cluster = None
    best_score = -1.0
    for c in clusters:
        served = _served_customers_in_cluster(sol, c)
        if not served:
            continue

        hub_count = {}
        for j in served:
            h = sol.cust_to_hub.get(j)
            if h is None:
                continue
            hub_count[h] = hub_count.get(h, 0) + 1
        if not hub_count:
            continue
        dominant_hub = max(hub_count, key=hub_count.get)
        pref = c.hub_pref.get(dominant_hub, 0.0)
        mismatch = 1.0 - pref
        if mismatch > best_score:
            best_score = mismatch
            best_cluster = c
    if best_cluster is None:
        random_removal(sol, data, tt, rng)
        return
    victims = _served_customers_in_cluster(sol, best_cluster)
    if not victims:
        random_removal(sol, data, tt, rng)
        return
    _remove_customers_from_sol(sol, victims)
    refresh_all_timing(sol, data, tt)


def boundary_regret_removal(sol, data, tt, rng,
                              service_structure=None, service_cfg=None):

    if service_structure is None:
        shaw_removal(sol, data, tt, rng)
        return
    n_remove_default = max(2, len(data.J) // 10)
    served = [j for j in data.J if j not in sol.unserved]
    if len(served) < 2:
        return
    cust_id_to_idx = service_structure.customer_id_to_idx
    gaps = []
    for j in served:
        idx = cust_id_to_idx.get(j)
        if idx is None:
            continue
        row = service_structure.hub_pref[idx]

        if row.size < 2:
            continue
        top2 = np.partition(-row, 1)[:2]
        p1, p2 = -top2[0], -top2[1]
        gaps.append((float(p1 - p2), j))
    if not gaps:
        random_removal(sol, data, tt, rng)
        return
    gaps.sort(key=lambda x: x[0])
    n_take = min(n_remove_default, len(gaps))
    victims = {gaps[i][1] for i in range(n_take)}
    _remove_customers_from_sol(sol, victims)
    refresh_all_timing(sol, data, tt)


def inactive_hub_probe_removal(sol, data, tt, rng,
                                service_structure=None, service_cfg=None):

    if service_structure is None or not service_structure.clusters:
        random_removal(sol, data, tt, rng)
        return
    inactive_hubs = [h for h in data.H if h not in sol.active_hubs]
    if not inactive_hubs:
        random_removal(sol, data, tt, rng)
        return
    clusters = service_structure.clusters

    best = None
    for c in clusters:
        pref_inactive = [(c.hub_pref.get(h, 0.0), h) for h in inactive_hubs]
        if not pref_inactive:
            continue
        pref_inactive.sort(reverse=True)
        top_pref, top_h = pref_inactive[0]
        if top_pref <= 0:
            continue
        victims = _served_customers_in_cluster(sol, c)
        if not victims:
            continue
        if best is None or top_pref > best[0]:
            best = (top_pref, c, victims, top_h)
    if best is None:
        random_removal(sol, data, tt, rng)
        return
    _, target_cluster, victims, target_hub = best
    _remove_customers_from_sol(sol, victims)
    refresh_all_timing(sol, data, tt)


    medoid = target_cluster.medoid
    if medoid not in victims:
        return

    w = data.customers[medoid].weight
    if w > data.l_K + 1e-9:
        return

    if 2 * tt.t_hj_K[target_hub][medoid] > data.e_K + 1e-9:
        return

    if 2 * tt.t_hD[target_hub] > data.e_D + 1e-9:
        return

    slack = (data.customers[medoid].t_due - data.customers[medoid].t_rel
             - tt.t_hD[target_hub] - tt.t_hj_K[target_hub][medoid])
    if slack <= 0:
        return

    new_gt = Gtrip(hub=target_hub, seq=[medoid])
    new_gr = Groute(hub=target_hub, trips=[new_gt])
    sol.groutes.append(new_gr)
    new_at = Atrip(hub=target_hub, pkgs=[medoid])
    new_ar = Aroute(trips=[new_at])
    sol.aroutes.append(new_ar)
    sol.active_hubs.add(target_hub)
    sol.unserved.discard(medoid)
    sol.rebuild_cust_indexes()
    refresh_all_timing(sol, data, tt)

    if not sol.feasible:

        sol.groutes.remove(new_gr)
        sol.aroutes.remove(new_ar)
        sol.unserved.add(medoid)
        sol.active_hubs.discard(target_hub) if not any(
            g.hub == target_hub for g in sol.all_gtrips()
        ) and not any(a.hub == target_hub for a in sol.all_atrips()) else None
        sol.rebuild_cust_indexes()
        refresh_all_timing(sol, data, tt)


DESTROY_OPS_STRUCTURE = {
    "CR":  cluster_removal,
    "ACR": adjacent_cluster_removal,
    "HMR": hub_mismatch_cluster_removal,
    "BRR": boundary_regret_removal,
    "IHP": inactive_hub_probe_removal,
}
DESTROY_NAMES_STRUCTURE = list(DESTROY_OPS_STRUCTURE.keys())
