from __future__ import annotations
from enum import Enum
from dataclasses import dataclass
import math


class DistanceMode(Enum):
    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan"


def _dist(p, q, mode):
    if mode == DistanceMode.EUCLIDEAN:
        return math.hypot(p[0] - q[0], p[1] - q[1])
    elif mode == DistanceMode.MANHATTAN:
        return abs(p[0] - q[0]) + abs(p[1] - q[1])
    raise ValueError(f"Unknown distance mode: {mode}")


@dataclass
class TravelTimes:

    t_hD: list[float]
    t_hj_K: list[list[float]]
    t_jh_K: list[list[float]]
    t_jj_K: list[list[float]]
    mode: DistanceMode

    @classmethod
    def build(
        cls,
        customer_coords,
        hub_coords,
        fc_coord,
        uav_v,
        ugv_v,
        mode,
        hand_D = 0.0,
        hand_K = 0.0,
    ):
        n_j = len(customer_coords)
        n_h = len(hub_coords)
        t_hD = [_dist(fc_coord, hub_coords[h], mode) / uav_v + hand_D for h in range(n_h)]
        t_hj_K = [[_dist(hub_coords[h], customer_coords[j], mode) / ugv_v + hand_K
                   for j in range(n_j)] for h in range(n_h)]
        t_jh_K = [[_dist(customer_coords[j], hub_coords[h], mode) / ugv_v + hand_K
                   for h in range(n_h)] for j in range(n_j)]
        t_jj_K = [[(_dist(customer_coords[a], customer_coords[b], mode) / ugv_v + hand_K)
                   if a != b else float("inf")
                   for b in range(n_j)] for a in range(n_j)]
        return cls(t_hD=t_hD, t_hj_K=t_hj_K, t_jh_K=t_jh_K, t_jj_K=t_jj_K, mode=mode)


    def gtrip_eta(self, hub, seq):

        if not seq:
            return 0.0
        eta = self.t_hj_K[hub][seq[0]]
        for i in range(len(seq) - 1):
            eta += self.t_jj_K[seq[i]][seq[i + 1]]
        eta += self.t_jh_K[seq[-1]][hub]
        return eta
