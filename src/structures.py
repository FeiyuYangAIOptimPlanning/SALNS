from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import itertools


class _IDGen:

    def __init__(self):
        self._counters = {}

    def next(self, kind):
        if kind not in self._counters:
            self._counters[kind] = itertools.count(0)
        return next(self._counters[kind])

    def reset(self):
        self._counters = {}


ID_GEN = _IDGen()


@dataclass
class Customer:

    id: int
    code: str
    coord: tuple[float, float]
    t_rel: float
    t_due: float
    weight: float

    t_rel_H: Optional[float] = None
    t_due_H: Optional[float] = None
    t_due_FC: Optional[float] = None


@dataclass
class Hub:

    id: int
    code: str
    coord: tuple[float, float]


@dataclass
class FC:

    coord: tuple[float, float] = (0.0, 0.0)


@dataclass
class Atrip:

    hub: int
    pkgs: list[int] = field(default_factory=list)
    id: int = field(default_factory=lambda: ID_GEN.next("Atrip"))

    load: float = 0.0
    early: float = 0.0
    late: float = float("inf")
    arr_hub: float = 0.0
    dep_fc: float = 0.0
    return_fc: float = 0.0
    feasible: bool = True


@dataclass
class Gtrip:

    hub: int
    seq: list[int] = field(default_factory=list)
    id: int = field(default_factory=lambda: ID_GEN.next("Gtrip"))

    load: float = 0.0
    eta: float = 0.0
    early: float = 0.0
    late: float = float("inf")
    dep: float = 0.0
    ret: float = 0.0
    cust_arr: dict[int, float] = field(default_factory=dict)
    feasible: bool = True


@dataclass
class Aroute:

    trips: list[Atrip] = field(default_factory=list)
    uav_id: int = field(default_factory=lambda: ID_GEN.next("Aroute"))
    feasible: bool = True


@dataclass
class Groute:

    hub: int
    trips: list[Gtrip] = field(default_factory=list)
    ugv_id: int = field(default_factory=lambda: ID_GEN.next("Groute"))
    feasible: bool = True


@dataclass
class Solution:

    active_hubs: set[int] = field(default_factory=set)
    aroutes: list[Aroute] = field(default_factory=list)
    groutes: list[Groute] = field(default_factory=list)
    unserved: set[int] = field(default_factory=set)

    cust_to_atrip: dict[int, Atrip] = field(default_factory=dict)
    cust_to_gtrip: dict[int, Gtrip] = field(default_factory=dict)
    cust_to_hub: dict[int, int] = field(default_factory=dict)

    cost_cache: Optional[float] = None
    feasible: bool = True


    def all_atrips(self):
        return [a for r in self.aroutes for a in r.trips]

    def all_gtrips(self):
        return [g for r in self.groutes for g in r.trips]

    def atrips_of_hub(self, h):
        return [a for a in self.all_atrips() if a.hub == h]

    def gtrips_of_hub(self, h):
        return [g for g in self.all_gtrips() if g.hub == h]

    def groutes_of_hub(self, h):
        return [r for r in self.groutes if r.hub == h]

    def aroute_of_atrip(self, atrip):
        for r in self.aroutes:
            if atrip in r.trips:
                return r
        return None

    def groute_of_gtrip(self, gtrip):
        for r in self.groutes:
            if gtrip in r.trips:
                return r
        return None

    def rebuild_cust_indexes(self):

        self.cust_to_atrip.clear()
        self.cust_to_gtrip.clear()
        self.cust_to_hub.clear()
        for a in self.all_atrips():
            for j in a.pkgs:
                self.cust_to_atrip[j] = a
                self.cust_to_hub[j] = a.hub
        for g in self.all_gtrips():
            for j in g.seq:
                self.cust_to_gtrip[j] = g

    def is_fully_served(self, J):
        return len(self.unserved) == 0 and all(j in self.cust_to_atrip for j in J) \
               and all(j in self.cust_to_gtrip for j in J)

    def clean_empty(self):

        for r in list(self.aroutes):
            r.trips = [t for t in r.trips if len(t.pkgs) > 0]
            if not r.trips:
                self.aroutes.remove(r)
        for r in list(self.groutes):
            r.trips = [t for t in r.trips if len(t.seq) > 0]
            if not r.trips:
                self.groutes.remove(r)

        referenced_hubs = {a.hub for a in self.all_atrips()} | {g.hub for g in self.all_gtrips()}
        self.active_hubs &= referenced_hubs
