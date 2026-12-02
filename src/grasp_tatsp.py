# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 2 (DCE770 - Heurísticas e Metaheurísticas)
# Framework GRASP e Heurísticas Construtivas / Busca Local para o Trigger Arc TSP (TA-TSP)
# Referência: Salvà Soler, J.; de Lambertye, G. (2025) - arXiv:2508.08477v3

from __future__ import annotations

import ctypes
import math
import os
import random
import subprocess
import time
import numpy as np

from solver_mip import ATSPMIPSolver

NEIGHBORHOOD_CODES = {
    "TwoOpt": 1,
    "2-Opt": 1,
    "2opt": 1,
    "SwapTwo": 2,
    "Swap": 2,
    "swap": 2,
    "Relocate": 3,
    "relocate": 3,
}


def _load_core_library() -> ctypes.CDLL:
    src_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_path = os.path.join(src_dir, "ta_tsp_core.cpp")
    so_path = os.path.join(src_dir, "libta_tsp_core.so")

    need_compile = not os.path.exists(so_path)
    if not need_compile and os.path.exists(cpp_path):
        need_compile = os.path.getmtime(cpp_path) > os.path.getmtime(so_path)

    if need_compile:
        cmd = [
            "g++",
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-shared",
            cpp_path,
            "-o",
            so_path,
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(so_path)

    lib.load_instance.argtypes = [ctypes.c_char_p]
    lib.load_instance.restype = ctypes.c_void_p

    lib.free_instance.argtypes = [ctypes.c_void_p]
    lib.free_instance.restype = None

    lib.get_num_nodes.argtypes = [ctypes.c_void_p]
    lib.get_num_nodes.restype = ctypes.c_int

    lib.get_num_arcs.argtypes = [ctypes.c_void_p]
    lib.get_num_arcs.restype = ctypes.c_int

    lib.get_num_relations.argtypes = [ctypes.c_void_p]
    lib.get_num_relations.restype = ctypes.c_int

    lib.get_arcs_data.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.get_arcs_data.restype = None

    lib.evaluate_tour.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.evaluate_tour.restype = ctypes.c_double

    lib.construct_src.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.construct_src.restype = ctypes.c_int

    lib.construct_rgc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.construct_rgc.restype = ctypes.c_int

    lib.compute_mip_bias_costs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_mip_bias_costs.restype = None

    lib.multi_neighborhood_local_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.multi_neighborhood_local_search.restype = ctypes.c_double

    return lib


_CORE_LIB: ctypes.CDLL | None = None


def get_core_lib() -> ctypes.CDLL:
    global _CORE_LIB
    if _CORE_LIB is None:
        _CORE_LIB = _load_core_library()
    return _CORE_LIB


class TATSPSolver:
    """
    Encapsula uma instância do Trigger Arc TSP (TA-TSP) e expõe todas as
    heurísticas construtivas, busca local multi-vizinhança e meta-heurística GRASP
    propostas por Salvà Soler e de Lambertye (2025).
    """

    def __init__(self, instance_path: str, seed: int | None = None, mip_workers: int = 4):
        if not os.path.exists(instance_path):
            raise FileNotFoundError(f"Instância não encontrada: {instance_path}")

        self.instance_path = instance_path
        self.lib = get_core_lib()
        self._handle = self.lib.load_instance(instance_path.encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Falha ao carregar instância: {instance_path}")

        self.n = int(self.lib.get_num_nodes(self._handle))
        self.m = int(self.lib.get_num_arcs(self._handle))
        self.r = int(self.lib.get_num_relations(self._handle))

        self.arcs_u = np.zeros(self.m, dtype=np.int32)
        self.arcs_v = np.zeros(self.m, dtype=np.int32)
        self.base_costs = np.zeros(self.m, dtype=np.float64)
        self.lib.get_arcs_data(
            self._handle,
            self.arcs_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.arcs_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.base_costs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.mip_workers = mip_workers
        self._atsp_solver: ATSPMIPSolver | None = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.free_instance(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _get_atsp_solver(self) -> ATSPMIPSolver:
        if self._atsp_solver is None:
            self._atsp_solver = ATSPMIPSolver(
                self.n, self.arcs_u, self.arcs_v, num_workers=self.mip_workers
            )
        return self._atsp_solver

    def _next_seed(self) -> int:
        return self.rng.randint(1, 2**62 - 1)

    def evaluate_tour(self, tour: list[int] | np.ndarray) -> float:
        arr = np.asarray(tour, dtype=np.int32)
        if len(arr) != self.n:
            return float("inf")
        return float(
            self.lib.evaluate_tour(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            )
        )

    # -------------------------------------------------------------------------
    # Heurísticas Construtivas (Seção 3.3)
    # -------------------------------------------------------------------------

    def _construct_once_src(self) -> tuple[list[int] | None, float]:
        out_tour = np.zeros(self.n, dtype=np.int32)
        out_cost = ctypes.c_double(float("inf"))
        ok = self.lib.construct_src(
            self._handle,
            ctypes.c_uint64(self._next_seed()),
            out_tour.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(out_cost),
        )
        if not ok:
            return None, float("inf")
        return out_tour.tolist(), float(out_cost.value)

    def _construct_once_rgc(self, alpha: float = 0.1) -> tuple[list[int] | None, float]:
        out_tour = np.zeros(self.n, dtype=np.int32)
        out_cost = ctypes.c_double(float("inf"))
        ok = self.lib.construct_rgc(
            self._handle,
            ctypes.c_double(alpha),
            ctypes.c_uint64(self._next_seed()),
            out_tour.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(out_cost),
        )
        if not ok:
            return None, float("inf")
        return out_tour.tolist(), float(out_cost.value)

    def _construct_once_mip_alpha(
        self, alpha: float = 0.1, mip_time_limit: float = 2.0
    ) -> tuple[list[int] | None, float]:
        # Perturbação aditiva: c'_ij = c_ij + alpha * U(-1, 1)
        noise = self.np_rng.uniform(-1.0, 1.0, size=self.m)
        perturbed = self.base_costs + alpha * noise
        pool = self._get_atsp_solver().solve_pool(
            perturbed, time_limit=mip_time_limit, seed=self._next_seed()
        )
        best_tour = None
        best_cost = float("inf")
        for t in pool:
            c = self.evaluate_tour(t)
            if c < best_cost:
                best_cost = c
                best_tour = t
        return best_tour, best_cost

    def _construct_once_mip_beta(
        self, beta: float = 1.5, mip_time_limit: float = 2.0
    ) -> tuple[list[int] | None, float]:
        # Perturbação multiplicativa: c'_ij = c_ij * (beta * U(0, 1))
        factors = beta * self.np_rng.uniform(0.0, 1.0, size=self.m)
        perturbed = self.base_costs * factors
        pool = self._get_atsp_solver().solve_pool(
            perturbed, time_limit=mip_time_limit, seed=self._next_seed()
        )
        best_tour = None
        best_cost = float("inf")
        for t in pool:
            c = self.evaluate_tour(t)
            if c < best_cost:
                best_cost = c
                best_tour = t
        return best_tour, best_cost

    def _construct_once_mip_bias(
        self, alpha: float = 0.1, beta: float = 3.0, mip_time_limit: float = 2.0
    ) -> tuple[list[int] | None, float]:
        # Perturbação tendenciosa (MIP Bias): acumula penalidade proporcional a p_r * c_r
        perturbed = np.zeros(self.m, dtype=np.float64)
        self.lib.compute_mip_bias_costs(
            self._handle,
            ctypes.c_double(alpha),
            ctypes.c_double(beta),
            ctypes.c_uint64(self._next_seed()),
            perturbed.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        pool = self._get_atsp_solver().solve_pool(
            perturbed, time_limit=mip_time_limit, seed=self._next_seed()
        )
        best_tour = None
        best_cost = float("inf")
        for t in pool:
            c = self.evaluate_tour(t)
            if c < best_cost:
                best_cost = c
                best_tour = t
        return best_tour, best_cost

    def run_construction(
        self,
        method: str = "mip_bias",
        n_trials: int = 1,
        alpha: float = 0.1,
        beta: float = 3.0,
        mip_time_limit: float = 2.0,
    ) -> dict:
        """Executa múltiplas tentativas de uma heurística construtiva e registra a melhor solução."""
        t0 = time.perf_counter()
        best_tour: list[int] | None = None
        best_cost = float("inf")
        successes = 0

        m_key = method.lower()
        for _ in range(max(1, n_trials)):
            if m_key in ("src", "simple_randomized"):
                tour, cost = self._construct_once_src()
            elif m_key in ("rgc", "randomized_greedy"):
                tour, cost = self._construct_once_rgc(alpha=alpha)
            elif m_key in ("mip_alpha", "mip_rand_alpha"):
                tour, cost = self._construct_once_mip_alpha(
                    alpha=alpha, mip_time_limit=mip_time_limit
                )
            elif m_key in ("mip_beta", "mip_rand_beta"):
                tour, cost = self._construct_once_mip_beta(
                    beta=beta, mip_time_limit=mip_time_limit
                )
            elif m_key in ("mip_bias", "mip_biased"):
                tour, cost = self._construct_once_mip_bias(
                    alpha=alpha, beta=beta, mip_time_limit=mip_time_limit
                )
            else:
                raise ValueError(f"Heurística construtiva desconhecida: {method}")

            if tour is not None and math.isfinite(cost):
                successes += 1
                if cost < best_cost:
                    best_cost = cost
                    best_tour = tour

        elapsed = time.perf_counter() - t0
        return {
            "method": method,
            "tour": best_tour,
            "cost": best_cost,
            "trials": n_trials,
            "successes": successes,
            "found": best_tour is not None,
            "runtime": elapsed,
        }

    # -------------------------------------------------------------------------
    # Busca Local Multi-Vizinhança (Seção 3.4 - Algoritmo 2)
    # -------------------------------------------------------------------------

    def local_search(
        self,
        tour: list[int],
        neighborhoods: list[str] | tuple[str, ...] = ("TwoOpt", "SwapTwo", "Relocate"),
        max_time: float = 60.0,
    ) -> tuple[list[int], float]:
        if max_time <= 0.0 or not neighborhoods:
            return list(tour), self.evaluate_tour(tour)

        nh_codes = np.array(
            [NEIGHBORHOOD_CODES[nh] for nh in neighborhoods], dtype=np.int32
        )
        tour_arr = np.asarray(tour, dtype=np.int32).copy()

        best_cost = float(
            self.lib.multi_neighborhood_local_search(
                self._handle,
                tour_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                nh_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                len(nh_codes),
                ctypes.c_double(max_time),
            )
        )
        return tour_arr.tolist(), best_cost

    # -------------------------------------------------------------------------
    # Meta-heurística GRASP Completa (Seção 3.2 - Algoritmo 1 e Seção 4.9)
    # -------------------------------------------------------------------------

    def grasp(
        self,
        time_limit: float = 60.0,
        mip_time_limit: float = 2.0,
        alpha: float = 0.1,
        beta: float = 3.0,
        construction: str = "mip_bias",
        neighborhoods: list[str] | tuple[str, ...] = ("TwoOpt", "SwapTwo", "Relocate"),
        max_iterations: int | None = None,
        verbose: bool = False,
    ) -> dict:
        """
        Executa o Algoritmo 1 (GRASP) combinando construção estocástica (padrão: MIP Bias
        com alpha=0.1, beta=3.0 e limite MIP de 2s) com Busca Local Multi-Vizinhança
        (TwoOpt, SwapTwo, Relocate) dentro do orçamento de tempo global (padrão: 60s).
        """
        t_start = time.perf_counter()
        best_tour: list[int] | None = None
        best_cost = float("inf")
        iterations = 0
        feasible_constructions = 0
        history: list[tuple[int, float, float]] = []

        c_key = construction.lower()

        while True:
            elapsed = time.perf_counter() - t_start
            rem = time_limit - elapsed
            if rem <= 0.02:
                break
            if max_iterations is not None and iterations >= max_iterations:
                break

            iterations += 1
            step_mip_limit = min(mip_time_limit, rem)

            # Fase 1: Construção
            if c_key in ("src", "simple_randomized"):
                cand_tour, cand_cost = self._construct_once_src()
            elif c_key in ("rgc", "randomized_greedy"):
                cand_tour, cand_cost = self._construct_once_rgc(alpha=alpha)
            elif c_key in ("mip_alpha", "mip_rand_alpha"):
                cand_tour, cand_cost = self._construct_once_mip_alpha(
                    alpha=alpha, mip_time_limit=step_mip_limit
                )
            elif c_key in ("mip_beta", "mip_rand_beta"):
                cand_tour, cand_cost = self._construct_once_mip_beta(
                    beta=beta, mip_time_limit=step_mip_limit
                )
            elif c_key in ("mip_bias", "mip_biased"):
                cand_tour, cand_cost = self._construct_once_mip_bias(
                    alpha=alpha, beta=beta, mip_time_limit=step_mip_limit
                )
            else:
                raise ValueError(f"Construção desconhecida no GRASP: {construction}")

            if cand_tour is None or not math.isfinite(cand_cost):
                continue

            feasible_constructions += 1

            # Atualiza incumbente já com a solução construída caso supere a atual
            if cand_cost < best_cost - 1e-7:
                best_cost = cand_cost
                best_tour = list(cand_tour)

            # Fase 2: Busca Local Multi-Vizinhança (First-Improvement)
            rem_ls = time_limit - (time.perf_counter() - t_start)
            if rem_ls > 0.005 and neighborhoods:
                ls_tour, ls_cost = self.local_search(
                    cand_tour, neighborhoods=neighborhoods, max_time=rem_ls
                )
                if ls_cost < best_cost - 1e-7:
                    best_cost = ls_cost
                    best_tour = ls_tour
                    now_el = time.perf_counter() - t_start
                    history.append((iterations, now_el, best_cost))
                    if verbose:
                        print(
                            f"  [Iter {iterations:4d} | {now_el:6.2f}s] Novo melhor custo: {best_cost:.2f}"
                        )
            else:
                now_el = time.perf_counter() - t_start
                if not history or best_cost < history[-1][2] - 1e-7:
                    history.append((iterations, now_el, best_cost))

        total_runtime = time.perf_counter() - t_start
        return {
            "method": "grasp",
            "construction": construction,
            "neighborhoods": list(neighborhoods),
            "alpha": alpha,
            "beta": beta,
            "tour": best_tour,
            "cost": best_cost,
            "found": best_tour is not None,
            "iterations": iterations,
            "feasible_constructions": feasible_constructions,
            "runtime": total_runtime,
            "history": history,
        }

