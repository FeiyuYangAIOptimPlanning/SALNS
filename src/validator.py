from __future__ import annotations
from dataclasses import dataclass, field
import logging

from .structures import Solution, Gtrip, Atrip
from .data_loader import DataContainer
from .travel_times import TravelTimes

log = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    ok: bool = True
    failures: list[tuple[str, str]] = field(default_factory=list)

    def fail(self, eq, msg):
        self.ok = False
        self.failures.append((eq, msg))

    def render(self):
        if self.ok:
            return "All checks passed."
        lines = ["FAILURES:"]
        for eq, msg in self.failures:
            lines.append(f"  [{eq}] {msg}")
        return "\n".join(lines)


def reconstruct_arc_vars_from_seq(
    gtrip,
):
    lam = {}
    mu = {}
    gamma = {}
    seq = gtrip.seq
    if not seq:
        return lam, mu, gamma
    for j in seq:
        lam[j] = 0
        mu[j] = 0
    lam[seq[0]] = 1
    mu[seq[-1]] = 1
    for i in range(len(seq) - 1):
        gamma[(seq[i], seq[i + 1])] = 1
    return lam, mu, gamma


def validate_solution(
    sol,
    data,
    tt,
):
    rep = ValidationReport()


    seen_a = {}
    for ar in sol.aroutes:
        for a in ar.trips:
            for j in a.pkgs:
                if j in seen_a:
                    rep.fail("(2)", f"cust {j} in multiple Atrips")
                seen_a[j] = a
    for j in data.J:
        if j not in seen_a and j not in sol.unserved:
            rep.fail("(2)", f"cust {j} not in any Atrip and not unserved")


    for ar in sol.aroutes:
        for a in ar.trips:
            total = sum(data.customers[j].weight for j in a.pkgs)
            if total > data.l_D + 1e-6:
                rep.fail("(3)", f"Atrip {a.id} load {total:.2f} > l_D {data.l_D}")


    for ar in sol.aroutes:
        for a in ar.trips:
            for j in a.pkgs:
                need = data.customers[j].t_rel + tt.t_hD[a.hub]
                if a.arr_hub < need - 1e-6:
                    rep.fail("(4)", f"Atrip {a.id}: arr_hub {a.arr_hub:.2f} < "
                                      f"t_rel+t_hD of C{j} = {need:.2f}")


    for ar in sol.aroutes:
        for i in range(len(ar.trips) - 1):
            v, vn = ar.trips[i], ar.trips[i + 1]
            required = v.arr_hub + tt.t_hD[v.hub] + data.t_D_set + tt.t_hD[vn.hub]
            if vn.arr_hub < required - 1e-6:
                rep.fail("(6)", f"UAV {ar.uav_id}: trip gap violated "
                                 f"({vn.arr_hub:.2f} < {required:.2f})")


    seen_g = {}
    for gr in sol.groutes:
        for g in gr.trips:
            for j in g.seq:
                if j in seen_g:
                    rep.fail("(8)", f"cust {j} in multiple Gtrips")
                seen_g[j] = g
    for j in data.J:
        if j not in seen_g and j not in sol.unserved:
            rep.fail("(8)", f"cust {j} not in any Gtrip and not unserved")


    for gr in sol.groutes:
        for g in gr.trips:
            total = sum(data.customers[j].weight for j in g.seq)
            if total > data.l_K + 1e-6:
                rep.fail("(9)", f"Gtrip {g.id} load {total:.2f} > l_K")


    for gr in sol.groutes:
        for g in gr.trips:
            if len(g.seq) == 0:
                rep.fail("(11)", f"Empty Gtrip {g.id} should not exist")
            lam, mu, gamma = reconstruct_arc_vars_from_seq(g)
            if len(g.seq) > 0 and sum(lam.values()) != 1:
                rep.fail("(11)", f"Gtrip {g.id}: λ sum != 1")
            if len(g.seq) > 0 and sum(mu.values()) != 1:
                rep.fail("(11)", f"Gtrip {g.id}: μ sum != 1")


    for gr in sol.groutes:
        if gr.hub not in sol.active_hubs:
            rep.fail("(13/14)", f"Groute {gr.ugv_id}: hub {gr.hub} not active")


    for gr in sol.groutes:
        for g in gr.trips:
            for j in g.seq:
                arr = g.cust_arr.get(j)
                if arr is None:
                    rep.fail("(15)", f"Gtrip {g.id}: cust {j} has no arrival time")
                elif arr > data.customers[j].t_due + 1e-6:
                    rep.fail("(15)", f"cust {j}: arrived {arr:.2f} > due "
                                      f"{data.customers[j].t_due:.2f}")


    for gr in sol.groutes:
        for i in range(len(gr.trips) - 1):
            w, wn = gr.trips[i], gr.trips[i + 1]
            if wn.dep < w.ret + data.t_K_set - 1e-6:
                rep.fail("(16)", f"UGV {gr.ugv_id}: trip gap "
                                  f"({wn.dep:.2f} - {w.ret:.2f} < t_K_set)")


    for gr in sol.groutes:
        for g in gr.trips:
            if not g.seq:
                continue

            first = g.seq[0]
            if first not in g.cust_arr:
                rep.fail("(17)", f"Gtrip {g.id}: cust_arr missing for {first}")
                continue
            t_now = g.dep + tt.t_hj_K[g.hub][first]
            if abs(t_now - g.cust_arr[first]) > 1e-4:
                rep.fail("(17)", f"Gtrip {g.id}: first cust arr mismatch")
            ok_conservation = True
            for i in range(len(g.seq) - 1):
                t_now += tt.t_jj_K[g.seq[i]][g.seq[i + 1]]
                nxt = g.seq[i + 1]
                if nxt not in g.cust_arr:
                    rep.fail("(19)", f"Gtrip {g.id}: cust_arr missing for {nxt}")
                    ok_conservation = False
                    break
                if abs(t_now - g.cust_arr[nxt]) > 1e-4:
                    rep.fail("(19)", f"Gtrip {g.id}: cust {nxt} arr mismatch")
            if ok_conservation:
                ret_expected = t_now + tt.t_jh_K[g.seq[-1]][g.hub]
                if abs(ret_expected - g.ret) > 1e-4:
                    rep.fail("(18)", f"Gtrip {g.id}: return time mismatch")


    for gr in sol.groutes:
        for g in gr.trips:
            eta_expected = tt.gtrip_eta(g.hub, g.seq)
            if abs(eta_expected - g.eta) > 1e-4:
                rep.fail("(20)", f"Gtrip {g.id}: eta mismatch "
                                  f"({g.eta:.4f} vs {eta_expected:.4f})")
            if g.eta > data.e_K + 1e-6:
                rep.fail("(21)", f"Gtrip {g.id}: eta {g.eta:.2f} > e_K {data.e_K}")


    for j in data.J:
        if j in sol.unserved:
            continue
        a = sol.cust_to_atrip.get(j)
        g = sol.cust_to_gtrip.get(j)
        if a is None or g is None:
            rep.fail("(22)", f"cust {j}: atrip or gtrip missing")
            continue
        gr = sol.groute_of_gtrip(g)
        if gr is None:
            rep.fail("(22)", f"cust {j}: gtrip has no groute")
            continue
        if a.hub != gr.hub:
            rep.fail("(22)", f"cust {j}: Atrip hub {a.hub} != Groute hub {gr.hub}")


    for j in data.J:
        if j in sol.unserved:
            continue
        a = sol.cust_to_atrip.get(j)
        g = sol.cust_to_gtrip.get(j)
        if a is None or g is None:
            continue
        if g.dep < a.arr_hub - 1e-6:
            rep.fail("(23)", f"cust {j}: UGV dep {g.dep:.2f} < UAV arr_hub {a.arr_hub:.2f}")

    return rep
