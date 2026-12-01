from __future__ import annotations

import logging

from .structures import Atrip, Gtrip, Aroute, Groute, Solution, Customer


log = logging.getLogger(__name__)


def compute_gtrip_window(
    gtrip,
    data,
    tt,
):

    gtrip.eta = tt.gtrip_eta(gtrip.hub, gtrip.seq)
    gtrip.load = sum(data.customers[j].weight for j in gtrip.seq)

    if not gtrip.seq:
        gtrip.early, gtrip.late = 0.0, 0.0
        gtrip.feasible = True
        return


    earlys = []
    for j in gtrip.seq:
        t_rel_H = data.customers[j].t_rel_H

        if t_rel_H is None:
            t_rel_H = data.customers[j].t_rel + tt.t_hD[gtrip.hub]
        earlys.append(t_rel_H)
    gtrip.early = max(earlys)


    cum = 0.0
    prev = None
    late_candidates = []
    for j in gtrip.seq:
        if prev is None:
            cum += tt.t_hj_K[gtrip.hub][j]
        else:
            cum += tt.t_jj_K[prev][j]
        late_candidates.append(data.customers[j].t_due - cum)
        prev = j
    gtrip.late = min(late_candidates)
    gtrip.feasible = gtrip.late >= gtrip.early - 1e-9


def schedule_groute_backward(
    groute,
    data,
    tt,
):

    if not groute.trips:
        groute.feasible = True
        return

    n = len(groute.trips)

    for g in groute.trips:
        compute_gtrip_window(g, data, tt)

    groute.trips[-1].dep = groute.trips[-1].late
    groute.feasible = True

    for i in range(n - 2, -1, -1):
        w = groute.trips[i]
        w_next = groute.trips[i + 1]
        tentative = w_next.dep - data.t_K_set - w.eta
        w.dep = min(w.late, tentative)
        if w.dep < w.early - 1e-9:
            groute.feasible = False


    for g in groute.trips:
        if not g.seq:
            g.ret = g.dep
            continue
        t_now = g.dep + tt.t_hj_K[g.hub][g.seq[0]]
        g.cust_arr[g.seq[0]] = t_now

        if t_now > data.customers[g.seq[0]].t_due + 1e-9:
            g.feasible = False
            groute.feasible = False
        for i in range(len(g.seq) - 1):
            t_now += tt.t_jj_K[g.seq[i]][g.seq[i + 1]]
            g.cust_arr[g.seq[i + 1]] = t_now
            if t_now > data.customers[g.seq[i + 1]].t_due + 1e-9:
                g.feasible = False
                groute.feasible = False
        g.ret = t_now + tt.t_jh_K[g.seq[-1]][g.hub]


    for g in groute.trips:
        for j in g.seq:
            data.customers[j].t_due_H = g.dep
            data.customers[j].t_due_FC = g.dep - tt.t_hD[g.hub]


def compute_atrip_window(
    atrip,
    data,
    tt,
):

    atrip.load = sum(data.customers[j].weight for j in atrip.pkgs)

    if not atrip.pkgs:
        atrip.early, atrip.late = 0.0, float("inf")
        atrip.feasible = True
        return

    atrip.early = max(data.customers[j].t_rel + tt.t_hD[atrip.hub] for j in atrip.pkgs)

    lates = []
    for j in atrip.pkgs:
        t_due_H = data.customers[j].t_due_H
        if t_due_H is None:

            t_due_H = data.customers[j].t_due
        lates.append(t_due_H)
    atrip.late = min(lates)
    atrip.feasible = atrip.late >= atrip.early - 1e-9


def schedule_aroute_forward(
    aroute,
    data,
    tt,
):

    if not aroute.trips:
        aroute.feasible = True
        return

    for a in aroute.trips:
        compute_atrip_window(a, data, tt)

    aroute.feasible = True
    first = aroute.trips[0]
    first.arr_hub = first.early
    first.dep_fc = first.arr_hub - tt.t_hD[first.hub]
    first.return_fc = first.arr_hub + tt.t_hD[first.hub]
    if first.arr_hub > first.late + 1e-9:
        aroute.feasible = False

    for i in range(1, len(aroute.trips)):
        v = aroute.trips[i]
        v_prev = aroute.trips[i - 1]
        t_hD_curr = tt.t_hD[v.hub]
        earliest_feasible = v_prev.return_fc + data.t_D_set + t_hD_curr
        v.arr_hub = max(v.early, earliest_feasible)
        v.dep_fc = v.arr_hub - t_hD_curr
        v.return_fc = v.arr_hub + t_hD_curr
        if v.arr_hub > v.late + 1e-9:
            aroute.feasible = False


    for a in aroute.trips:
        for j in a.pkgs:
            data.customers[j].t_rel_H = a.arr_hub


def refresh_all_timing(
    sol,
    data,
    tt,
):


    for c in data.customers:
        c.t_rel_H = None
        c.t_due_H = None
        c.t_due_FC = None


    for aroute in sol.aroutes:
        schedule_aroute_forward(aroute, data, tt)


    for groute in sol.groutes:
        schedule_groute_backward(groute, data, tt)


    for aroute in sol.aroutes:

        for a in aroute.trips:
            compute_atrip_window(a, data, tt)
            if a.arr_hub > a.late + 1e-9:
                a.feasible = False
                aroute.feasible = False


    sol.feasible = (
        all(r.feasible for r in sol.aroutes)
        and all(r.feasible for r in sol.groutes)
    )


def touch_atrip(
    atrip,
    sol,
    data,
    tt,
):

    aroute = sol.aroute_of_atrip(atrip)
    if aroute is None:
        return
    schedule_aroute_forward(aroute, data, tt)

    affected_groutes = set()
    for j in atrip.pkgs:
        g = sol.cust_to_gtrip.get(j)
        if g is not None:
            gr = sol.groute_of_gtrip(g)
            if gr is not None:
                affected_groutes.add(id(gr))
    for gr in sol.groutes:
        if id(gr) in affected_groutes:
            schedule_groute_backward(gr, data, tt)

    for aroute2 in sol.aroutes:
        for a in aroute2.trips:
            compute_atrip_window(a, data, tt)
            if a.arr_hub > a.late + 1e-9:
                a.feasible = False
                aroute2.feasible = False


def touch_gtrip(
    gtrip,
    sol,
    data,
    tt,
):

    groute = sol.groute_of_gtrip(gtrip)
    if groute is None:
        return
    schedule_groute_backward(groute, data, tt)

    for aroute in sol.aroutes:
        need_reverify = False
        for a in aroute.trips:
            compute_atrip_window(a, data, tt)
            if a.arr_hub > a.late + 1e-9:
                a.feasible = False
                need_reverify = True
        if need_reverify:
            aroute.feasible = False


def touch_customer(
    j,
    sol,
    data,
    tt,
):
    a = sol.cust_to_atrip.get(j)
    g = sol.cust_to_gtrip.get(j)
    if a is not None:
        touch_atrip(a, sol, data, tt)
    if g is not None:
        touch_gtrip(g, sol, data, tt)
