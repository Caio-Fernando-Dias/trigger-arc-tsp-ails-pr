# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 3 (DCE770 - Heurísticas e Metaheurísticas)
# Meta-heurística Própria: A-ILS-PR
# (Adaptive Iterated Local Search com Memória Adaptativa de Gatilhos no MIP,
#  VND 4-Vizinhanças com Or-Opt(2) Acelerado por Prefixos e Path Relinking)

from __future__ import annotations

import ctypes
import math
import time
import numpy as np

from grasp_tatsp import TATSPSolver, get_core_lib


def _register_ails_bindings(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_ails_registered", False):
        return

    lib.ails_vnd_local_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
    ]
    lib.ails_vnd_local_search.restype = ctypes.c_double

    lib.ails_perturb_ruin_reinsert.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.ails_perturb_ruin_reinsert.restype = ctypes.c_double

    lib.ails_path_relink.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.ails_path_relink.restype = ctypes.c_double

    lib.compute_elite_mip_bias_costs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_elite_mip_bias_costs.restype = None

    lib._ails_registered = True


def _tour_distance(t1: list[int], t2: list[int]) -> int:
    """Distância posicional (número de vértices em posições distintas, exceto depósito 0)."""
    return sum(1 for a, b in zip(t1[1:], t2[1:]) if a != b)


class AILSPRSolver(TATSPSolver):
    """
    Implementa a meta-heurística própria A-ILS-PR para o Trigger Arc TSP (TA-TSP).

    Diferenças estruturais frente ao GRASP da literatura (Salvà Soler & de Lambertye, 2025):
      1. Memória Adaptativa de Elite no MIP: aproveita posições médias e frequência de arcos
         do conjunto elite, aplicando viés assimétrico pelo ganho líquido real Δ_r = c(r) - c(b).
      2. Busca Local VND Acelerada (C++20): reordena para Relocate -> OrOpt(2) -> SwapTwo -> TwoOpt,
         adicionando realocação de blocos de 2 nós e cache exato de soma de prefixos.
      3. Ciclo Rápido de ILS + Path Relinking: intensifica/diversifica via Ruína-e-Reinserção
         viável e Path Relinking direcionado entre soluções elite sem depender exclusivamente do
         solver MIP em toda iteração.
    """

    def __init__(self, instance_path: str, seed: int | None = None, mip_workers: int = 4):
        super().__init__(instance_path, seed=seed, mip_workers=mip_workers)
        _register_ails_bindings(self.lib)
        self._arc_lookup = {(int(self.arcs_u[e]), int(self.arcs_v[e])): e for e in range(self.m)}

    def vnd_local_search(self, tour: list[int], max_time: float = 60.0) -> tuple[list[int], float]:
        if max_time <= 0.0:
            return list(tour), self.evaluate_tour(tour)
        arr = np.asarray(tour, dtype=np.int32).copy()
        cost = float(
            self.lib.ails_vnd_local_search(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_double(max_time),
            )
        )
        return arr.tolist(), cost

    def perturb_ruin_reinsert(
        self, tour: list[int], ruin_frac: float = 0.15, rcl_k: int = 2
    ) -> tuple[list[int], float]:
        arr = np.asarray(tour, dtype=np.int32).copy()
        cost = float(
            self.lib.ails_perturb_ruin_reinsert(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_double(ruin_frac),
                ctypes.c_int(rcl_k),
                ctypes.c_uint64(self._next_seed()),
            )
        )
        return arr.tolist(), cost

    def path_relink(
        self, tour_a: list[int], guide_b: list[int], max_steps: int | None = None, max_time: float = 1.0
    ) -> tuple[list[int], float]:
        steps = max_steps if max_steps is not None else self.n
        a_arr = np.asarray(tour_a, dtype=np.int32)
        b_arr = np.asarray(guide_b, dtype=np.int32)
        out_arr = np.zeros(self.n, dtype=np.int32)
        cost = float(
            self.lib.ails_path_relink(
                self._handle,
                a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_int(steps),
                ctypes.c_double(max_time),
            )
        )
        return out_arr.tolist(), cost

    def _compute_elite_stats(self, elite_pool: list[tuple[float, list[int]]]) -> tuple[np.ndarray, np.ndarray]:
        pos_avg = np.zeros(self.n, dtype=np.float64)
        arc_freq = np.zeros(self.m, dtype=np.float64)
        if not elite_pool:
            perm = list(range(1, self.n))
            self.rng.shuffle(perm)
            for idx, v in enumerate(perm, start=1):
                pos_avg[v] = float(idx)
            return pos_avg, arc_freq

        weights = [1.0 / (rank + 1.0) for rank in range(len(elite_pool))]
        w_sum = sum(weights)
        for w, (_, tour) in zip(weights, elite_pool):
            wn = w / w_sum
            for pos_idx in range(1, self.n):
                pos_avg[tour[pos_idx]] += wn * float(pos_idx)
            for k in range(self.n):
                u = tour[k]
                v = tour[k + 1] if k + 1 < self.n else 0
                a_idx = self._arc_lookup.get((u, v), -1)
                if a_idx >= 0:
                    arc_freq[a_idx] += wn
        return pos_avg, arc_freq

    def _construct_elite_mip_pool(
        self,
        elite_pool: list[tuple[float, list[int]]],
        alpha_rel: float,
        beta_dist: float,
        freq_weight: float,
        explore_rate: float,
        mip_time_limit: float,
    ) -> list[tuple[float, list[int]]]:
        pos_avg, arc_freq = self._compute_elite_stats(elite_pool)
        modified = np.zeros(self.m, dtype=np.float64)
        self.lib.compute_elite_mip_bias_costs(
            self._handle,
            pos_avg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            arc_freq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(alpha_rel),
            ctypes.c_double(beta_dist),
            ctypes.c_double(freq_weight),
            ctypes.c_double(explore_rate),
            ctypes.c_uint64(self._next_seed()),
            modified.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        raw_tours = self._get_atsp_solver().solve_pool(
            modified, time_limit=mip_time_limit, seed=self._next_seed()
        )
        scored: list[tuple[float, list[int]]] = []
        for t in raw_tours:
            c = self.evaluate_tour(t)
            if math.isfinite(c):
                scored.append((c, t))
        scored.sort(key=lambda x: x[0])
        return scored

    def _update_elite(
        self,
        elite_pool: list[tuple[float, list[int]]],
        cost: float,
        tour: list[int],
        max_elite: int = 8,
    ) -> bool:
        if not math.isfinite(cost):
            return False
        min_dist = max(2, self.n // 10)
        for idx, (ec, et) in enumerate(elite_pool):
            if _tour_distance(tour, et) < min_dist:
                if cost < ec - 1e-7:
                    elite_pool[idx] = (cost, list(tour))
                    elite_pool.sort(key=lambda x: x[0])
                    return True
                return False
        if len(elite_pool) < max_elite:
            elite_pool.append((cost, list(tour)))
            elite_pool.sort(key=lambda x: x[0])
            return True
        if cost < elite_pool[-1][0] - 1e-7:
            elite_pool[-1] = (cost, list(tour))
            elite_pool.sort(key=lambda x: x[0])
            return True
        return False

    def solve_ails_pr(
        self,
        time_limit: float = 60.0,
        mip_time_limit: float = 1.5,
        alpha_rel: float = 0.25,
        beta_dist: float = 3.0,
        max_elite: int = 8,
        verbose: bool = False,
    ) -> dict:
        """
        Executa a meta-heurística própria A-ILS-PR dentro do limite de tempo definido.
        """
        t_start = time.perf_counter()
        best_tour: list[int] | None = None
        best_cost = float("inf")
        elite_pool: list[tuple[float, list[int]]] = []
        history: list[tuple[int, float, float]] = []

        # ------------------------------------------------------------------
        # Fase 1: Construção inicial diversificada (Pool CP-SAT + VND)
        # ------------------------------------------------------------------
        init_mip_t = min(mip_time_limit, max(0.3, time_limit * 0.2))
        init_pool = self._construct_elite_mip_pool(
            elite_pool=[],
            alpha_rel=alpha_rel,
            beta_dist=beta_dist,
            freq_weight=0.0,
            explore_rate=1.0,
            mip_time_limit=init_mip_t,
        )

        # Fallback construtivo caso o pool inicial não retorne ciclo
        if not init_pool:
            for a_try in (0.05, 0.15, 0.30):
                t_rgc, c_rgc = self._construct_once_rgc(alpha=a_try)
                if t_rgc is not None and math.isfinite(c_rgc):
                    init_pool.append((c_rgc, t_rgc))
                    break

        # Refina até 4 rotas distintas do pool inicial via VND completo
        refined_seeds = 0
        for _, cand_t in init_pool:
            if refined_seeds >= 4:
                break
            rem = time_limit - (time.perf_counter() - t_start)
            if rem <= 0.05:
                break
            if any(_tour_distance(cand_t, et) < max(2, self.n // 12) for _, et in elite_pool):
                continue
            ls_t, ls_c = self.vnd_local_search(cand_t, max_time=min(rem, max(0.5, time_limit * 0.15)))
            refined_seeds += 1
            self._update_elite(elite_pool, ls_c, ls_t, max_elite=max_elite)
            if ls_c < best_cost - 1e-7:
                best_cost = ls_c
                best_tour = list(ls_t)
                now_el = time.perf_counter() - t_start
                history.append((0, now_el, best_cost))
                if verbose:
                    print(f"  [Init {refined_seeds:2d} | {now_el:6.2f}s] Melhor custo: {best_cost:.2f}")

        if best_tour is None:
            return {
                "method": "ails_pr",
                "tour": None,
                "cost": float("inf"),
                "found": False,
                "iterations": 0,
                "mip_restarts": 1,
                "pr_calls": 0,
                "runtime": time.perf_counter() - t_start,
                "history": history,
            }

        # ------------------------------------------------------------------
        # Fase 2: Laço Adaptativo ILS + Path Relinking + Elite-MIP Restarts
        # ------------------------------------------------------------------
        cur_tour = list(best_tour)
        cur_cost = best_cost
        iterations = 0
        mip_restarts = 1
        pr_calls = 0
        no_improve_ils = 0
        ruin_frac = 0.12
        last_mip_time = time.perf_counter()

        stag_iter_limit = max(12, min(45, 900 // max(1, self.n)))
        stag_time_limit = max(1.8, min(6.0, time_limit * 0.15))

        while True:
            now = time.perf_counter()
            rem = time_limit - (now - t_start)
            if rem <= 0.02:
                break

            iterations += 1

            # Seleciona base: intensifica no ótimo global ou em membro aleatório do top-3 elite
            if len(elite_pool) > 1 and self.rng.random() < 0.35:
                base_tour = list(elite_pool[self.rng.randrange(min(3, len(elite_pool)))][1])
            else:
                base_tour = list(cur_tour if self.rng.random() < 0.45 else best_tour)

            # Perturbação Ruína-e-Reconstrução consciente de gatilhos + VND 4-vizinhanças
            pert_tour, _ = self.perturb_ruin_reinsert(base_tour, ruin_frac=ruin_frac, rcl_k=2)
            rem = time_limit - (time.perf_counter() - t_start)
            if rem <= 0.01:
                break
            ls_tour, ls_cost = self.vnd_local_search(pert_tour, max_time=rem)

            improved_global = False
            if ls_cost < best_cost - 1e-7:
                best_cost = ls_cost
                best_tour = list(ls_tour)
                cur_tour = list(ls_tour)
                cur_cost = ls_cost
                improved_global = True
                now_el = time.perf_counter() - t_start
                history.append((iterations, now_el, best_cost))
                if verbose:
                    print(f"  [ILS {iterations:4d} | {now_el:6.2f}s] Novo melhor: {best_cost:.2f}")
            elif ls_cost <= best_cost * 1.015 or ls_cost < cur_cost:
                cur_tour = list(ls_tour)
                cur_cost = ls_cost

            self._update_elite(elite_pool, ls_cost, ls_tour, max_elite=max_elite)

            # Path Relinking periódico entre solução corrente e guia elite distinta
            rem = time_limit - (time.perf_counter() - t_start)
            if len(elite_pool) >= 2 and rem > 0.08 and (improved_global or iterations % 2 == 0):
                candidates_g = [t for _, t in elite_pool if _tour_distance(ls_tour, t) >= 4]
                if candidates_g:
                    guide = self.rng.choice(candidates_g)
                    pr_calls += 1
                    pr_tour, pr_cost = self.path_relink(
                        ls_tour, guide, max_steps=self.n, max_time=min(0.6, rem * 0.25)
                    )
                    if math.isfinite(pr_cost) and pr_cost < elite_pool[-1][0]:
                        rem_pr = time_limit - (time.perf_counter() - t_start)
                        if rem_pr > 0.02:
                            pr_ls_t, pr_ls_c = self.vnd_local_search(pr_tour, max_time=rem_pr)
                            self._update_elite(elite_pool, pr_ls_c, pr_ls_t, max_elite=max_elite)
                            if pr_ls_c < best_cost - 1e-7:
                                best_cost = pr_ls_c
                                best_tour = list(pr_ls_t)
                                cur_tour = list(pr_ls_t)
                                cur_cost = pr_ls_c
                                improved_global = True
                                now_el = time.perf_counter() - t_start
                                history.append((iterations, now_el, best_cost))
                                if verbose:
                                    print(f"  [PR  {iterations:4d} | {now_el:6.2f}s] Novo melhor: {best_cost:.2f}")

            if improved_global:
                no_improve_ils = 0
                ruin_frac = 0.12
            else:
                no_improve_ils += 1
                ruin_frac = min(0.32, ruin_frac + 0.025)

            # Reinício com Elite Trigger-Memory MIP quando ILS estagna
            now = time.perf_counter()
            rem = time_limit - (now - t_start)
            if (
                no_improve_ils >= stag_iter_limit
                or (now - last_mip_time >= stag_time_limit and no_improve_ils >= 4)
            ) and rem > 1.2:
                mip_restarts += 1
                last_mip_time = now
                no_improve_ils = 0
                ruin_frac = 0.14

                # Alterna ciclos de intensificação (freq < 0) e diversificação (freq > 0)
                if mip_restarts % 2 == 0:
                    exp_rate, f_w = 0.14, -0.05
                else:
                    exp_rate, f_w = 0.45, +0.08

                step_mip_t = min(mip_time_limit, rem * 0.35)
                new_pool = self._construct_elite_mip_pool(
                    elite_pool=elite_pool,
                    alpha_rel=alpha_rel,
                    beta_dist=beta_dist,
                    freq_weight=f_w,
                    explore_rate=exp_rate,
                    mip_time_limit=step_mip_t,
                )
                for _, mtour in new_pool[:2]:
                    rem_v = time_limit - (time.perf_counter() - t_start)
                    if rem_v <= 0.02:
                        break
                    vtour, vcost = self.vnd_local_search(mtour, max_time=rem_v)
                    self._update_elite(elite_pool, vcost, vtour, max_elite=max_elite)
                    if vcost < best_cost - 1e-7:
                        best_cost = vcost
                        best_tour = list(vtour)
                        now_el = time.perf_counter() - t_start
                        history.append((iterations, now_el, best_cost))
                        if verbose:
                            print(f"  [MIP {iterations:4d} | {now_el:6.2f}s] Novo melhor: {best_cost:.2f}")
                    cur_tour = list(vtour)
                    cur_cost = vcost

        total_runtime = time.perf_counter() - t_start
        return {
            "method": "ails_pr",
            "tour": best_tour,
            "cost": best_cost,
            "found": best_tour is not None,
            "iterations": iterations,
            "mip_restarts": mip_restarts,
            "pr_calls": pr_calls,
            "elite_size": len(elite_pool),
            "runtime": total_runtime,
            "history": history,
        }

