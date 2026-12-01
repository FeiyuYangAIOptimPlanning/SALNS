from __future__ import annotations
import numpy as np
from copy import deepcopy

import logging

from .structures import Solution, Atrip, Gtrip, Aroute, Groute, ID_GEN
from .timing_subproblem import refresh_all_timing, compute_atrip_window, compute_gtrip_window
from .costs import cost


log = logging.getLogger(__name__)


K_PRESCREEN_GTRIP = 10
K_PRESCREEN_ATRIP = 8


def set_prescreen(k_gtrip = None, k_atrip = None):

    global K_PRESCREEN_GTRIP, K_PRESCREEN_ATRIP
    if k_gtrip is not None:
        K_PRESCREEN_GTRIP = int(k_gtrip)
    if k_atrip is not None:
        K_PRESCREEN_ATRIP = int(k_atrip)
    log.info(f"repair prescreen set: K_GTRIP={K_PRESCREEN_GTRIP}, K_ATRIP={K_PRESCREEN_ATRIP}")


ENABLE_FRESH_FALLBACK = False
FAST_REPAIR = True


def set_fresh_fallback(enabled):
    global ENABLE_FRESH_FALLBACK
    ENABLE_FRESH_FALLBACK = bool(enabled)
    log.info(f"repair fresh-vehicle fallback: {ENABLE_FRESH_FALLBACK}")


def set_fast_repair(enabled):
    global FAST_REPAIR
    FAST_REPAIR = bool(enabled)
    log.info(f"repair fast (in-place, no deepcopy): {FAST_REPAIR}")


def _prescreen_with_fresh(opts_sorted, k, fresh_kind):

    kept = opts_sorted[:k]
    if ENABLE_FRESH_FALLBACK and not any(o["kind"] == fresh_kind for o in kept):
        for o in opts_sorted:
            if o["kind"] == fresh_kind:
                kept = kept + [o]
                break
    return kept


def _apply_gtrip_option(sol, j, opt, data,
                        tt):

    kind = opt["kind"]
    if kind == "EXIST_GT":
        gt = opt["gt"]
        pos = opt["pos"]
        gt.seq.insert(pos, j)
    elif kind == "NEW_GT_EXIST_GR":
        gr = opt["groute"]
        new_gt = Gtrip(hub=gr.hub, seq=[j])
        gr.trips.append(new_gt)
    elif kind == "NEW_GT_NEW_GR":
        h = opt["hub"]
        new_gt = Gtrip(hub=h, seq=[j])
        new_gr = Groute(hub=h, trips=[new_gt])
        sol.groutes.append(new_gr)
        sol.active_hubs.add(h)
    else:
        raise ValueError(f"Unknown gtrip option kind: {kind}")


def _apply_atrip_option(sol, j, opt, data,
                        tt):
    kind = opt["kind"]
    if kind == "EXIST_AT":
        a = opt["atrip"]
        a.pkgs.append(j)
    elif kind == "NEW_AT_EXIST_AR":
        ar = opt["aroute"]
        h = opt["hub"]
        new_at = Atrip(hub=h, pkgs=[j])
        ar.trips.append(new_at)
    elif kind == "NEW_AT_NEW_AR":
        h = opt["hub"]
        new_at = Atrip(hub=h, pkgs=[j])
        new_ar = Aroute(trips=[new_at])
        sol.aroutes.append(new_ar)
    else:
        raise ValueError(f"Unknown atrip option kind: {kind}")


def _local_gtrip_cost(opt, j, data, tt,
                      sol):
    kind = opt["kind"]
    if kind == "EXIST_GT":
        gt = opt["gt"]
        pos = opt["pos"]
        old_eta = gt.eta
        trial_seq = gt.seq[:pos] + [j] + gt.seq[pos:]
        new_eta = tt.gtrip_eta(gt.hub, trial_seq)
        return data.cost_K_trav * (new_eta - old_eta)
    elif kind == "NEW_GT_EXIST_GR":
        gr = opt["groute"]
        new_eta = tt.gtrip_eta(gr.hub, [j])
        return data.cost_K_trav * new_eta
    elif kind == "NEW_GT_NEW_GR":
        h = opt["hub"]
        new_eta = tt.gtrip_eta(h, [j])
        c = data.cost_K_trav * new_eta + data.cost_K_inv
        if h not in sol.active_hubs:
            c += data.cost_H
        return c
    return float("inf")


def _local_atrip_cost(opt, data, tt):
    kind = opt["kind"]
    if kind == "EXIST_AT":
        return 0.0
    elif kind == "NEW_AT_EXIST_AR":
        h = opt["hub"]
        return 2 * data.cost_D_trav * tt.t_hD[h]
    elif kind == "NEW_AT_NEW_AR":
        h = opt["hub"]
        return 2 * data.cost_D_trav * tt.t_hD[h] + data.cost_D_inv
    return float("inf")


def _enumerate_gtrip_options(sol, j, data,
                             tt):

    opts = []
    w_j = data.customers[j].weight

    for gt in sol.all_gtrips():
        if gt.load + w_j > data.l_K + 1e-9:
            continue
        for pos in range(len(gt.seq) + 1):
            trial_seq = gt.seq[:pos] + [j] + gt.seq[pos:]
            new_eta = tt.gtrip_eta(gt.hub, trial_seq)
            if new_eta > data.e_K + 1e-9:
                continue
            opts.append({"kind": "EXIST_GT", "gt": gt, "pos": pos, "hub": gt.hub})

    for gr in sol.groutes:
        new_eta = tt.gtrip_eta(gr.hub, [j])
        if new_eta > data.e_K + 1e-9:
            continue
        if w_j > data.l_K + 1e-9:
            continue

        if 2 * tt.t_hj_K[gr.hub][j] > data.e_K + 1e-9:
            continue
        opts.append({"kind": "NEW_GT_EXIST_GR", "groute": gr, "hub": gr.hub})

    for h in data.H:
        new_eta = tt.gtrip_eta(h, [j])
        if new_eta > data.e_K + 1e-9:
            continue
        if w_j > data.l_K + 1e-9:
            continue
        if 2 * tt.t_hj_K[h][j] > data.e_K + 1e-9:
            continue
        opts.append({"kind": "NEW_GT_NEW_GR", "hub": h})
    return opts


def _enumerate_atrip_options(sol, j, hub_j,
                             data, tt):
    opts = []
    w_j = data.customers[j].weight


    for a in sol.atrips_of_hub(hub_j):
        if a.load + w_j <= data.l_D + 1e-9:
            opts.append({"kind": "EXIST_AT", "atrip": a, "hub": hub_j})

    for ar in sol.aroutes:
        if w_j <= data.l_D + 1e-9:
            opts.append({"kind": "NEW_AT_EXIST_AR", "aroute": ar, "hub": hub_j})

    if w_j <= data.l_D + 1e-9:
        opts.append({"kind": "NEW_AT_NEW_AR", "hub": hub_j})
    return opts


def _apply_pair_inplace(sol, j, gt_opt, at_opt,
                        data, tt):

    gk = gt_opt["kind"]
    was_active = (gt_opt["hub"] in sol.active_hubs) if gk == "NEW_GT_NEW_GR" else None
    _apply_gtrip_option(sol, j, gt_opt, data, tt)
    _apply_atrip_option(sol, j, at_opt, data, tt)
    return {"gt": (gk, gt_opt, was_active), "at": (at_opt["kind"], at_opt)}


def _undo_pair_inplace(sol, undo):

    ak, at_opt = undo["at"]
    if ak == "EXIST_AT":
        at_opt["atrip"].pkgs.pop()
    elif ak == "NEW_AT_EXIST_AR":
        at_opt["aroute"].trips.pop()
    elif ak == "NEW_AT_NEW_AR":
        sol.aroutes.pop()
    gk, gt_opt, was_active = undo["gt"]
    if gk == "EXIST_GT":
        gt_opt["gt"].seq.pop(gt_opt["pos"])
    elif gk == "NEW_GT_EXIST_GR":
        gt_opt["groute"].trips.pop()
    elif gk == "NEW_GT_NEW_GR":
        sol.groutes.pop()
        if not was_active:
            sol.active_hubs.discard(gt_opt["hub"])


def _try_option_pair_inplace(
    sol, j, gt_opt, at_opt,
    data, tt,
    base_cost, noise_factor = 1.0,
):


    if at_opt["hub"] != gt_opt["hub"]:
        return None
    undo = _apply_pair_inplace(sol, j, gt_opt, at_opt, data, tt)
    refresh_all_timing(sol, data, tt)
    ok = sol.feasible
    if ok:
        for gg in sol.all_gtrips():
            for jj in gg.seq:
                arr = gg.cust_arr.get(jj)
                if arr is None or arr > data.customers[jj].t_due + 1e-6:
                    ok = False
                    break
            if not ok:
                break
    delta = (cost(sol, data, tt) - base_cost) if ok else None
    _undo_pair_inplace(sol, undo)
    return None if delta is None else delta * noise_factor


def _try_option_pair(
    base_sol,
    j,
    gt_opt,
    at_opt,
    data,
    tt,
    base_cost,
    noise_factor = 1.0,
):

    if FAST_REPAIR:
        return _try_option_pair_inplace(base_sol, j, gt_opt, at_opt, data, tt,
                                        base_cost, noise_factor)
    sol_try = deepcopy(base_sol)


    gt_opt_new = _relocate_option(gt_opt, sol_try)
    at_opt_new = _relocate_option(at_opt, sol_try)
    if gt_opt_new is None or at_opt_new is None:
        return None
    _apply_gtrip_option(sol_try, j, gt_opt_new, data, tt)
    sol_try.unserved.discard(j)
    sol_try.rebuild_cust_indexes()

    hub_j = sol_try.cust_to_hub.get(j)
    if hub_j is None:

        hub_j = at_opt_new["hub"]

    if at_opt_new["hub"] != (gt_opt_new.get("hub") if "hub" in gt_opt_new
                             else _hub_of_gt_opt(gt_opt_new)):
        return None
    _apply_atrip_option(sol_try, j, at_opt_new, data, tt)
    sol_try.rebuild_cust_indexes()
    refresh_all_timing(sol_try, data, tt)
    if not sol_try.feasible:
        return None

    for gg in sol_try.all_gtrips():
        for jj in gg.seq:
            arr = gg.cust_arr.get(jj)
            if arr is None or arr > data.customers[jj].t_due + 1e-6:
                return None
    delta = cost(sol_try, data, tt) - base_cost
    return delta * noise_factor


def _hub_of_gt_opt(opt):
    if "hub" in opt:
        return opt["hub"]
    if opt["kind"] == "EXIST_GT":
        return opt["gt"].hub
    if opt["kind"] == "NEW_GT_EXIST_GR":
        return opt["groute"].hub
    raise ValueError("Cannot determine hub of gt_opt")


def _relocate_option(opt, sol_try):

    new_opt = dict(opt)
    kind = opt["kind"]
    if kind == "EXIST_GT":
        target_id = opt["gt"].id
        found = None
        for gr in sol_try.groutes:
            for g in gr.trips:
                if g.id == target_id:
                    found = g
                    break
            if found:
                break
        if found is None:
            return None
        new_opt["gt"] = found
    elif kind == "NEW_GT_EXIST_GR":
        target_id = opt["groute"].ugv_id
        found = None
        for gr in sol_try.groutes:
            if gr.ugv_id == target_id:
                found = gr
                break
        if found is None:
            return None
        new_opt["groute"] = found
    elif kind == "EXIST_AT":
        target_id = opt["atrip"].id
        found = None
        for ar in sol_try.aroutes:
            for a in ar.trips:
                if a.id == target_id:
                    found = a
                    break
            if found:
                break
        if found is None:
            return None
        new_opt["atrip"] = found
    elif kind == "NEW_AT_EXIST_AR":
        target_id = opt["aroute"].uav_id
        found = None
        for ar in sol_try.aroutes:
            if ar.uav_id == target_id:
                found = ar
                break
        if found is None:
            return None
        new_opt["aroute"] = found

    return new_opt


def greedy_insertion(
    sol,
    data,
    tt,
    rng,
    use_noise = False,
):

    unserved_list = list(sol.unserved)
    rng.shuffle(unserved_list)

    for j in unserved_list:
        gtrip_opts = _enumerate_gtrip_options(sol, j, data, tt)
        if not gtrip_opts:
            log.warning(f"GI: customer {j} has no gtrip option")
            continue

        gtrip_opts.sort(key=lambda o: _local_gtrip_cost(o, j, data, tt, sol))
        gtrip_opts = _prescreen_with_fresh(gtrip_opts, K_PRESCREEN_GTRIP, "NEW_GT_NEW_GR")

        base_cost = cost(sol, data, tt)
        best = None

        for gt_opt in gtrip_opts:
            hub_j = _hub_of_gt_opt(gt_opt)
            atrip_opts = _enumerate_atrip_options(sol, j, hub_j, data, tt)
            if not atrip_opts:
                continue
            atrip_opts.sort(key=lambda o: _local_atrip_cost(o, data, tt))
            atrip_opts = _prescreen_with_fresh(atrip_opts, K_PRESCREEN_ATRIP, "NEW_AT_NEW_AR")
            for at_opt in atrip_opts:
                nf = 1.0 if not use_noise else float(rng.uniform(0.1, 1.0))
                delta = _try_option_pair(sol, j, gt_opt, at_opt, data, tt,
                                         base_cost, noise_factor=nf)
                if delta is None:
                    continue
                if best is None or delta < best[0]:
                    best = (delta, gt_opt, at_opt)

        if best is None:
            log.warning(f"GI: customer {j} has no feasible (gt, at) pair")
            if FAST_REPAIR:
                refresh_all_timing(sol, data, tt)
            continue

        _, gt_opt, at_opt = best

        _apply_gtrip_option(sol, j, gt_opt, data, tt)
        sol.unserved.discard(j)
        sol.rebuild_cust_indexes()
        _apply_atrip_option(sol, j, at_opt, data, tt)
        sol.rebuild_cust_indexes()
        refresh_all_timing(sol, data, tt)


def greedy_insertion_noise(
    sol,
    data,
    tt,
    rng,
):
    greedy_insertion(sol, data, tt, rng, use_noise=True)


REPAIR_OPS = {
    "GI":  greedy_insertion,
    "GIN": greedy_insertion_noise,
}
REPAIR_NAMES = list(REPAIR_OPS.keys())


SERVICE_INACTIVE_HUB_RESERVE = 2


def _candidate_hub_set_for_customer(
    sol, j, service_structure, service_cfg,
):

    hubs = set(sol.active_hubs)
    if service_structure is None:
        return hubs

    hubs.update(service_structure.top_hubs.get(j, []))

    cid = service_structure.cluster_id_of_customer.get(j)
    cid_to_c = {c.id: c for c in service_structure.clusters}
    if cid is not None and cid in cid_to_c:
        c_own = cid_to_c[cid]
        if c_own.preferred_hub >= 0:
            hubs.add(c_own.preferred_hub)
        for nb in service_structure.cluster_graph.get(cid, []):
            c_nb = cid_to_c.get(nb)
            if c_nb is not None and c_nb.preferred_hub >= 0:
                hubs.add(c_nb.preferred_hub)

    j_idx = service_structure.customer_id_to_idx.get(j)
    if j_idx is not None:
        n_hub = service_structure.hub_pref.shape[1]
        order = np.argsort(-service_structure.hub_pref[j_idx])
        added = 0
        for h_local_idx in order:
            hid = service_structure.idx_to_hub_id[int(h_local_idx)]
            if hid not in sol.active_hubs:
                hubs.add(hid)
                added += 1
                if added >= SERVICE_INACTIVE_HUB_RESERVE:
                    break
    return hubs


def _enumerate_gtrip_options_service_guided(
    sol, j, data, tt,
    service_structure, service_cfg,
):

    base_opts = _enumerate_gtrip_options(sol, j, data, tt)
    if service_structure is None:
        return base_opts
    candidate_hubs = _candidate_hub_set_for_customer(
        sol, j, service_structure, service_cfg
    )


    if not candidate_hubs:
        return base_opts
    filt = []
    for opt in base_opts:
        hub_h = _hub_of_gt_opt(opt) if "hub" in opt or opt["kind"] != "NEW_GT_NEW_GR" \
                                     else opt["hub"]
        if hub_h in candidate_hubs:
            filt.append(opt)
    if not filt:
        return base_opts
    return filt


def _service_guided_unserved_order(
    sol, data, service_structure,
):

    unserved = list(sol.unserved)
    if service_structure is None:
        return unserved
    cust_id_to_idx = service_structure.customer_id_to_idx
    bucket_by_cluster = {}
    no_cluster = []
    for j in unserved:
        cid = service_structure.cluster_id_of_customer.get(j)
        if cid is None:
            no_cluster.append(j)
        else:
            bucket_by_cluster.setdefault(cid, []).append(j)
    cid_to_c = {c.id: c for c in service_structure.clusters}
    ordered = []
    for cid in sorted(bucket_by_cluster.keys()):
        c = cid_to_c.get(cid)
        members = bucket_by_cluster[cid]
        if c is None:
            ordered.extend(members)
            continue
        medoid_idx = cust_id_to_idx.get(c.medoid, None)
        def key_fn(j):
            t_due = data.customers[j].t_due
            j_idx = cust_id_to_idx.get(j, None)
            d_med = (service_structure.D_cust[j_idx, medoid_idx]
                     if (j_idx is not None and medoid_idx is not None)
                     else 0.0)
            return (t_due, d_med)
        members.sort(key=key_fn)
        ordered.extend(members)
    ordered.extend(no_cluster)
    return ordered


def service_greedy_insertion(
    sol, data, tt, rng,
    service_structure=None, service_cfg=None, use_noise = False,
):

    if service_structure is None:
        greedy_insertion(sol, data, tt, rng, use_noise=use_noise)
        return


    ordered = _service_guided_unserved_order(sol, data, service_structure)

    handled = set()
    for j in ordered:
        if j not in sol.unserved or j in handled:
            continue
        gtrip_opts = _enumerate_gtrip_options_service_guided(
            sol, j, data, tt, service_structure, service_cfg
        )
        if not gtrip_opts:

            gtrip_opts = _enumerate_gtrip_options(sol, j, data, tt)
        if not gtrip_opts:
            log.warning(f"SGI: customer {j} has no gtrip option")
            continue


        gtrip_opts_sorted = sorted(
            gtrip_opts,
            key=lambda o: _local_gtrip_cost(o, j, data, tt, sol),
        )

        active_set = sol.active_hubs
        kept_inactive = []
        for o in gtrip_opts_sorted:
            h_o = _hub_of_gt_opt(o)
            if h_o not in active_set:
                kept_inactive.append(o)
            if len(kept_inactive) >= SERVICE_INACTIVE_HUB_RESERVE:
                break
        top_active = gtrip_opts_sorted[:K_PRESCREEN_GTRIP]

        merged = list(top_active)
        seen_ids = set(id(x) for x in merged)
        for o in kept_inactive:
            if id(o) not in seen_ids:
                merged.append(o)
                seen_ids.add(id(o))


        if ENABLE_FRESH_FALLBACK and not any(o["kind"] == "NEW_GT_NEW_GR" for o in merged):
            for o in gtrip_opts_sorted:
                if o["kind"] == "NEW_GT_NEW_GR":
                    merged.append(o)
                    break
        gtrip_opts = merged

        base_cost = cost(sol, data, tt)
        best = None

        for gt_opt in gtrip_opts:
            hub_j = _hub_of_gt_opt(gt_opt)
            atrip_opts = _enumerate_atrip_options(sol, j, hub_j, data, tt)
            if not atrip_opts:
                continue
            atrip_opts.sort(key=lambda o: _local_atrip_cost(o, data, tt))
            atrip_opts = _prescreen_with_fresh(atrip_opts, K_PRESCREEN_ATRIP, "NEW_AT_NEW_AR")
            for at_opt in atrip_opts:
                nf = 1.0 if not use_noise else float(rng.uniform(0.1, 1.0))
                delta = _try_option_pair(sol, j, gt_opt, at_opt, data, tt,
                                          base_cost, noise_factor=nf)
                if delta is None:
                    continue
                if best is None or delta < best[0]:
                    best = (delta, gt_opt, at_opt)

        if best is None:

            if FAST_REPAIR:
                refresh_all_timing(sol, data, tt)
            continue

        _, gt_opt, at_opt = best
        _apply_gtrip_option(sol, j, gt_opt, data, tt)
        sol.unserved.discard(j)
        sol.rebuild_cust_indexes()
        _apply_atrip_option(sol, j, at_opt, data, tt)
        sol.rebuild_cust_indexes()
        refresh_all_timing(sol, data, tt)
        handled.add(j)


    if sol.unserved:
        log.info(f"SGI fallback to baseline GI for {len(sol.unserved)} customers")
        greedy_insertion(sol, data, tt, rng, use_noise=use_noise)


def service_greedy_insertion_noise(
    sol, data, tt, rng,
    service_structure=None, service_cfg=None,
):
    service_greedy_insertion(
        sol, data, tt, rng,
        service_structure=service_structure,
        service_cfg=service_cfg,
        use_noise=True,
    )


REPAIR_OPS_STRUCTURE = {
    "SGI":  service_greedy_insertion,
    "SGIN": service_greedy_insertion_noise,
}
REPAIR_NAMES_STRUCTURE = list(REPAIR_OPS_STRUCTURE.keys())
