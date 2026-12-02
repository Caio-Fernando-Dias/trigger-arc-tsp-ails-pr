# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 2 (DCE770 - Heurísticas e Metaheurísticas)
# Resolução dos subproblemas MIP de TSP estático (Seção 3.3) e do modelo exato TA-TSP (Apêndice A)

from __future__ import annotations

import math
import time
import numpy as np
from ortools.sat.python import cp_model
from ortools.linear_solver import pywraplp


class _TourPoolCallback(cp_model.CpSolverSolutionCallback):
    """Coleta o pool de ciclos hamiltonianos inteiros descobertos durante a busca MIP/CP-SAT."""

    def __init__(self, n: int, arcs_u: np.ndarray, arcs_v: np.ndarray, bvars: list):
        super().__init__()
        self.n = n
        self.arcs_u = arcs_u
        self.arcs_v = arcs_v
        self.bvars = bvars
        self.tours: list[list[int]] = []

    def on_solution_callback(self) -> None:
        succ = [0] * self.n
        for e, bv in enumerate(self.bvars):
            if self.BooleanValue(bv):
                succ[int(self.arcs_u[e])] = int(self.arcs_v[e])
        tour = []
        cur = 0
        visited = set()
        for _ in range(self.n):
            if cur in visited:
                return
            visited.add(cur)
            tour.append(cur)
            cur = succ[cur]
        if cur == 0 and len(tour) == self.n:
            self.tours.append(tour)


class ATSPMIPSolver:
    """
    Resolvedor MIP para o Problema do Caixeiro-Viajante Assimétrico (ATSP) estático
    gerado pelas heurísticas construtivas baseadas em perturbação (Seção 3.3 do artigo).

    Reutiliza a estrutura topológica do grafo entre iterações do GRASP, atualizando
    apenas o vetor de custos perturbados c'(a) a cada chamada.
    """

    def __init__(self, n: int, arcs_u: np.ndarray, arcs_v: np.ndarray, num_workers: int = 4):
        self.n = int(n)
        self.m = len(arcs_u)
        self.arcs_u = np.asarray(arcs_u, dtype=np.int32)
        self.arcs_v = np.asarray(arcs_v, dtype=np.int32)
        self.num_workers = num_workers

        # Pré-constrói as variáveis binárias x_e e a restrição global de circuito hamiltoniano
        self.model = cp_model.CpModel()
        self.bvars = [self.model.NewBoolVar(f"x_{e}") for e in range(self.m)]
        circuit_arcs = [
            (int(self.arcs_u[e]), int(self.arcs_v[e]), self.bvars[e])
            for e in range(self.m)
        ]
        self.model.AddCircuit(circuit_arcs)

    def solve_pool(
        self,
        perturbed_costs: np.ndarray,
        time_limit: float = 2.0,
        seed: int = 0,
    ) -> list[list[int]]:
        """
        Resolve o ATSP estático com custos perturbados dentro do limite de tempo (padrão: 2.0s)
        e retorna o pool de rotas hamiltonianas viáveis encontradas (iniciando no depósito 0).
        """
        if time_limit <= 0.01:
            return []

        t0 = time.perf_counter()
        costs = np.asarray(perturbed_costs, dtype=np.float64)

        # Escalonamento inteiro de alta precisão para os coeficientes da função objetivo
        min_c = float(np.min(costs))
        span = float(np.max(costs) - min_c)
        scale = 1_000_000.0 if span < 1e6 else (1e12 / max(span, 1.0))
        int_costs = np.rint((costs - min_c) * scale).astype(np.int64)

        self.model.Minimize(
            cp_model.LinearExpr.WeightedSum(self.bvars, int_costs.tolist())
        )

        solver = cp_model.CpSolver()
        rem = max(0.02, time_limit - (time.perf_counter() - t0))
        solver.parameters.max_time_in_seconds = rem
        solver.parameters.num_search_workers = self.num_workers
        if seed > 0:
            solver.parameters.random_seed = int(seed % (2**31 - 1))

        cb = _TourPoolCallback(self.n, self.arcs_u, self.arcs_v, self.bvars)
        status = solver.Solve(self.model, cb)

        if not cb.tours and status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            succ = [0] * self.n
            for e, bv in enumerate(self.bvars):
                if solver.BooleanValue(bv):
                    succ[int(self.arcs_u[e])] = int(self.arcs_v[e])
            tour = []
            cur = 0
            for _ in range(self.n):
                tour.append(cur)
                cur = succ[cur]
            cb.tours.append(tour)

        return cb.tours


def solve_exact_tatsp_mip(filepath: str, time_limit: float = 60.0, backend: str = "CPSAT") -> dict:
    """
    Implementa o Modelo MIP Exato para o TA-TSP definido no Apêndice A do artigo
    (Equações 4 e 5a-5j) utilizando OR-Tools (CP-SAT por padrão, ou SCIP / HiGHS).

    Destinado ao benchmarking de instâncias pequenas do conjunto sintético RG (Seção 4.4 / Tabela 2).
    """
    t0 = time.perf_counter()
    with open(filepath, "r", encoding="utf-8") as f:
        header = f.readline().split()
        n, m, r = int(header[0]), int(header[1]), int(header[2])

        arcs_u = np.zeros(m, dtype=np.int32)
        arcs_v = np.zeros(m, dtype=np.int32)
        base_c = np.zeros(m, dtype=np.float64)
        ext_to_dense = {}

        for idx in range(m):
            parts = f.readline().split()
            ext_id = int(parts[0])
            arcs_u[idx] = int(parts[1])
            arcs_v[idx] = int(parts[2])
            base_c[idx] = float(parts[3])
            ext_to_dense[ext_id] = idx

        rel_dict: dict[tuple[int, int], float] = {}
        for _ in range(r):
            parts = f.readline().split()
            if not parts:
                break
            b = ext_to_dense[int(parts[1])]
            a = ext_to_dense[int(parts[4])]
            rel_dict[(b, a)] = float(parts[7])

    R_by_target: dict[int, list[tuple[int, float]]] = {}
    for (b, a), cr in rel_dict.items():
        R_by_target.setdefault(a, []).append((b, cr - base_c[a]))

    if backend.upper() == "CPSAT":
        model = cp_model.CpModel()
        x_vars = [model.NewBoolVar(f"x_{e}") for e in range(m)]
        u_vars = [model.NewIntVar(0, 0, "u_0")] + [
            model.NewIntVar(1, n - 1, f"u_{i}") for i in range(1, n)
        ]

        y_vars: dict[tuple[int, int], cp_model.IntVar] = {}
        z_vars: dict[tuple[int, int], cp_model.IntVar] = {}

        def get_z_cp(e1: int, e2: int) -> cp_model.IntVar:
            pair = (e1, e2)
            if pair not in z_vars:
                z_vars[pair] = model.NewBoolVar(f"z_{e1}_{e2}")
            return z_vars[pair]

        out_edges = [[] for _ in range(n)]
        in_edges = [[] for _ in range(n)]
        for e in range(m):
            out_edges[int(arcs_u[e])].append(e)
            in_edges[int(arcs_v[e])].append(e)

        # (5a) e (5b): Conservação de fluxo
        for i in range(n):
            model.Add(sum(x_vars[e] for e in out_edges[i]) == 1)
            model.Add(sum(x_vars[e] for e in in_edges[i]) == 1)

        # (5c) e (5d): MTZ u_i - u_j + N * x_ij <= N - 1 para j != 0
        for e in range(m):
            i, j = int(arcs_u[e]), int(arcs_v[e])
            if j != 0:
                model.Add(u_vars[i] - u_vars[j] + n * x_vars[e] <= n - 1)

        # (5e)-(5h) e (5j): Ativação da relação "last trigger"
        for a, trig_list in R_by_target.items():
            ua_idx = int(arcs_u[a])
            xa = x_vars[a]
            y_list = []
            for b, _ in trig_list:
                yb = model.NewBoolVar(f"y_{b}_{a}")
                y_vars[(b, a)] = yb
                y_list.append(yb)

            # (5e)
            sum_y_a = sum(y_list)
            model.Add(sum_y_a <= xa)

            for idx_b, (b, _) in enumerate(trig_list):
                y_ba = y_list[idx_b]
                xb = x_vars[b]
                ub_idx = int(arcs_u[b])

                # (5f)
                model.Add(y_ba <= xb)

                # (5g)
                if ub_idx != ua_idx:
                    model.Add(u_vars[ub_idx] + 1 <= u_vars[ua_idx] + n * (1 - y_ba))
                else:
                    model.Add(y_ba == 0)

                # (5h)
                z_ab = get_z_cp(a, b)
                model.Add(1 - z_ab <= sum_y_a + (1 - xa) + (1 - xb))

            # (5j)
            if len(trig_list) > 1:
                for i1 in range(len(trig_list)):
                    b = trig_list[i1][0]
                    y_ba = y_list[i1]
                    xb = x_vars[b]
                    for i2 in range(len(trig_list)):
                        if i1 == i2:
                            continue
                        c = trig_list[i2][0]
                        if c == b:
                            continue
                        y_ca = y_list[i2]
                        xc = x_vars[c]
                        z_cb = get_z_cp(c, b)
                        z_ac = get_z_cp(a, c)
                        model.Add(
                            y_ba <= y_ca + z_cb + z_ac + (1 - xc) + (1 - xb) + (1 - xa)
                        )

        # (5i): Precedência entre arcos
        for (e1, e2), z_var in z_vars.items():
            u1 = int(arcs_u[e1])
            u2 = int(arcs_u[e2])
            if u1 != u2:
                model.Add(u_vars[u1] <= u_vars[u2] + (n - 1) * (1 - z_var))

        # Função Objetivo (4) com escala exata de centésimos (100x)
        SCALE = 100
        obj_vars = list(x_vars)
        obj_coeffs = [int(round(base_c[e] * SCALE)) for e in range(m)]
        for (b, a), y_var in y_vars.items():
            obj_vars.append(y_var)
            obj_coeffs.append(int(round((rel_dict[(b, a)] - base_c[a]) * SCALE)))
        model.Minimize(cp_model.LinearExpr.WeightedSum(obj_vars, obj_coeffs))

        solver_cp = cp_model.CpSolver()
        rem_s = max(0.5, time_limit - (time.perf_counter() - t0))
        solver_cp.parameters.max_time_in_seconds = rem_s
        solver_cp.parameters.num_search_workers = 4
        status = solver_cp.Solve(model)

        elapsed = time.perf_counter() - t0
        best_cost = float("inf")
        dual_bound = float("nan")
        tour_cp: list[int] = []

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            succ = [-1] * n
            for e in range(m):
                if solver_cp.BooleanValue(x_vars[e]):
                    succ[int(arcs_u[e])] = int(arcs_v[e])
            if -1 not in succ:
                cur = 0
                seen = set()
                while cur not in seen:
                    seen.add(cur)
                    tour_cp.append(cur)
                    cur = succ[cur]
                if len(tour_cp) != n or cur != 0:
                    tour_cp = []
                else:
                    best_cost = float(solver_cp.ObjectiveValue()) / SCALE
            dual_bound = float(solver_cp.BestObjectiveBound()) / SCALE

        mip_gap_pct = (
            max(0.0, ((best_cost - dual_bound) / abs(dual_bound)) * 100.0)
            if (tour_cp and math.isfinite(dual_bound) and abs(dual_bound) > 1e-9)
            else float("inf")
        )
        return {
            "tour": tour_cp,
            "cost": best_cost,
            "dual_bound": dual_bound,
            "mip_gap_pct": mip_gap_pct,
            "runtime": elapsed,
        }

    solver = pywraplp.Solver.CreateSolver(backend)
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("HIGHS")

    x_vars = [solver.BoolVar(f"x_{e}") for e in range(m)]
    u_vars = [solver.IntVar(0, 0, "u_0")] + [
        solver.IntVar(1, n - 1, f"u_{i}") for i in range(1, n)
    ]

    y_vars: dict[tuple[int, int], pywraplp.Variable] = {}
    z_vars: dict[tuple[int, int], pywraplp.Variable] = {}

    def get_z(e1: int, e2: int) -> pywraplp.Variable:
        pair = (e1, e2)
        if pair not in z_vars:
            z_vars[pair] = solver.BoolVar(f"z_{e1}_{e2}")
        return z_vars[pair]

    out_edges = [[] for _ in range(n)]
    in_edges = [[] for _ in range(n)]
    for e in range(m):
        out_edges[int(arcs_u[e])].append(e)
        in_edges[int(arcs_v[e])].append(e)

    # (5a) e (5b): Conservação de fluxo
    for i in range(n):
        solver.Add(sum(x_vars[e] for e in out_edges[i]) == 1)
        solver.Add(sum(x_vars[e] for e in in_edges[i]) == 1)

    # (5c): MTZ u_i - u_j + N * x_ij <= N - 1 para j != 0
    for e in range(m):
        i, j = int(arcs_u[e]), int(arcs_v[e])
        if j != 0:
            solver.Add(u_vars[i] - u_vars[j] + n * x_vars[e] <= n - 1)

    # (5e)-(5h) e (5j): Ativação da relação "last trigger"
    for a, trig_list in R_by_target.items():
        ua_idx = int(arcs_u[a])
        for b, _ in trig_list:
            y_vars[(b, a)] = solver.BoolVar(f"y_{b}_{a}")

        # (5e)
        solver.Add(sum(y_vars[(b, a)] for b, _ in trig_list) <= x_vars[a])

        for b, _ in trig_list:
            y_ba = y_vars[(b, a)]
            ub_idx = int(arcs_u[b])

            # (5f)
            solver.Add(y_ba <= x_vars[b])

            # (5g)
            if ub_idx != ua_idx:
                solver.Add(u_vars[ub_idx] + 1 <= u_vars[ua_idx] + n * (1 - y_ba))
            else:
                solver.Add(y_ba == 0)

            # (5h)
            z_ab = get_z(a, b)
            solver.Add(
                1 - z_ab
                <= sum(y_vars[(c, a)] for c, _ in trig_list)
                + (1 - x_vars[a])
                + (1 - x_vars[b])
            )

        # (5j)
        if len(trig_list) > 1:
            for i1 in range(len(trig_list)):
                b = trig_list[i1][0]
                y_ba = y_vars[(b, a)]
                for i2 in range(len(trig_list)):
                    if i1 == i2:
                        continue
                    c = trig_list[i2][0]
                    if c == b:
                        continue
                    y_ca = y_vars[(c, a)]
                    z_cb = get_z(c, b)
                    z_ac = get_z(a, c)
                    solver.Add(
                        y_ba
                        <= y_ca
                        + z_cb
                        + z_ac
                        + (1 - x_vars[c])
                        + (1 - x_vars[b])
                        + (1 - x_vars[a])
                    )

    # (5i): Precedência entre arcos
    for (e1, e2), z_var in z_vars.items():
        u1 = int(arcs_u[e1])
        u2 = int(arcs_u[e2])
        if u1 != u2:
            solver.Add(u_vars[u1] <= u_vars[u2] + (n - 1) * (1 - z_var))

    # Função Objetivo (4)
    obj_terms = [base_c[e] * x_vars[e] for e in range(m)]
    for (b, a), y_var in y_vars.items():
        obj_terms.append((rel_dict[(b, a)] - base_c[a]) * y_var)
    solver.Minimize(sum(obj_terms))

    rem_ms = int(max(500.0, (time_limit - (time.perf_counter() - t0)) * 1000.0))
    solver.SetTimeLimit(rem_ms)
    status = solver.Solve()

    elapsed = time.perf_counter() - t0
    best_cost = float("inf")
    dual_bound = float("nan")
    tour: list[int] = []

    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        succ = [-1] * n
        for e in range(m):
            if x_vars[e].solution_value() > 0.5:
                succ[int(arcs_u[e])] = int(arcs_v[e])
        if -1 not in succ:
            cur = 0
            seen = set()
            while cur not in seen:
                seen.add(cur)
                tour.append(cur)
                cur = succ[cur]
            if len(tour) != n or cur != 0:
                tour = []
            else:
                best_cost = float(solver.Objective().Value())
        dual_bound = float(solver.Objective().BestBound())

    mip_gap_pct = (
        max(0.0, ((best_cost - dual_bound) / abs(dual_bound)) * 100.0)
        if (tour and dual_bound > 0)
        else float("inf")
    )

    return {
        "tour": tour,
        "cost": best_cost,
        "dual_bound": dual_bound,
        "mip_gap_pct": mip_gap_pct,
        "runtime": elapsed,
    }
