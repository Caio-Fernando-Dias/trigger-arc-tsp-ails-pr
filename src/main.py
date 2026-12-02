# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 2 (DCE770 - Heurísticas e Metaheurísticas)
# Interface de linha de comando (CLI) para execução individual da heurística GRASP no TA-TSP

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

from grasp_tatsp import TATSPSolver
from ails_pr_tatsp import AILSPRSolver
from solver_mip import solve_exact_tatsp_mip


def load_bks_map(project_root: str) -> dict[str, float]:
    csv_path = os.path.join(project_root, "instancias", "competition_solutions.csv")
    bks = {}
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                bks[row["instance_name"].strip()] = float(row["cost"])
    return bks


def resolve_instance_path(project_root: str, instance_arg: str) -> str:
    if os.path.exists(instance_arg):
        return instance_arg
    cand = os.path.join(project_root, instance_arg)
    if os.path.exists(cand):
        return cand
    inst_dir = os.path.join(project_root, "instancias")
    for sub in ("", "C1", "C2", "RG"):
        p = os.path.join(inst_dir, sub, instance_arg)
        if os.path.exists(p):
            return p
        if not instance_arg.endswith(".txt") and os.path.exists(p + ".txt"):
            return p + ".txt"
        gz_cand = p if p.endswith(".gz") else (p + ".gz" if p.endswith(".txt") else p + ".txt.gz")
        target_txt = gz_cand[:-3]
        if os.path.exists(gz_cand) and not os.path.exists(target_txt):
            import gzip
            import shutil
            with gzip.open(gz_cand, "rb") as f_in, open(target_txt, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            return target_txt
    return instance_arg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Meta-heurística GRASP com Construção Baseada em MIP para o Trigger Arc TSP (TA-TSP)"
    )
    parser.add_argument(
        "--instance",
        "-i",
        required=True,
        help="Caminho ou nome da instância (ex.: grf1.txt, C2/grf101.txt, RG/balanced_n_10_r_100_0.txt)",
    )
    parser.add_argument(
        "--method",
        "-m",
        default="ails_pr",
        choices=["grasp", "ails_pr", "src", "rgc", "mip_alpha", "mip_beta", "mip_bias", "exact_mip"],
        help="Método a executar (padrão: ails_pr)",
    )
    parser.add_argument(
        "--construction",
        default="mip_bias",
        choices=["src", "rgc", "mip_alpha", "mip_beta", "mip_bias"],
        help="Heurística construtiva usada dentro do GRASP (padrão: mip_bias)",
    )
    parser.add_argument(
        "--neighborhoods",
        nargs="*",
        default=["TwoOpt", "SwapTwo", "Relocate"],
        help="Operadores de busca local na ordem de aplicação (padrão: TwoOpt SwapTwo Relocate)",
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Parâmetro alpha (padrão: 0.1)")
    parser.add_argument("--beta", type=float, default=3.0, help="Parâmetro beta (padrão: 3.0)")
    parser.add_argument(
        "--time-limit",
        "-t",
        type=float,
        default=60.0,
        help="Limite de tempo total em segundos para GRASP ou MIP exato (padrão: 60.0s)",
    )
    parser.add_argument(
        "--mip-time-limit",
        type=float,
        default=2.0,
        help="Limite de tempo em segundos por subproblema MIP na construção (padrão: 2.0s)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Número de tentativas ao executar apenas uma heurística construtiva isolada",
    )
    parser.add_argument("--max-iterations", type=int, default=None, help="Limite opcional de iterações do GRASP")
    parser.add_argument("--seed", type=int, default=None, help="Semente aleatória opcional")
    parser.add_argument("--quiet", action="store_true", help="Oculta logs intermediários de melhoria")

    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inst_path = resolve_instance_path(project_root, args.instance)
    if not os.path.exists(inst_path):
        print(f"Erro: arquivo de instância não encontrado: {args.instance}", file=sys.stderr)
        sys.exit(1)

    inst_name = os.path.splitext(os.path.basename(inst_path))[0]
    bks_map = load_bks_map(project_root)

    if args.method == "exact_mip":
        print(f"Executando Modelo MIP Exato (Apêndice A) em '{inst_name}' (limite={args.time_limit}s)...")
        res = solve_exact_tatsp_mip(inst_path, time_limit=args.time_limit)
        solver_check = TATSPSolver(inst_path)
        verified_cost = solver_check.evaluate_tour(res["tour"]) if res["tour"] else float("inf")
        solver_check.close()
        print(f"  -> Solução viável encontrada: {bool(res['tour'])}")
        print(f"  -> Custo TA-TSP:              {verified_cost:.2f}")
        print(f"  -> Limite Dual (Lower Bound): {res['dual_bound']:.2f}")
        print(f"  -> Gap de Otimalidade MIP:    {res['mip_gap_pct']:.2f}%")
        print(f"  -> Tempo de Execução:         {res['runtime']:.2f}s")
        return

    if args.method == "ails_pr":
        solver = AILSPRSolver(inst_path, seed=args.seed)
        print(
            f"Instância: {inst_name} | Nós: {solver.n} | Arcos: {solver.m} | Relações: {solver.r}"
        )
        print(
            f"Executando A-ILS-PR (Etapa 3: tempo={args.time_limit}s, mip={args.mip_time_limit}s, "
            f"alpha_rel=0.25, beta={args.beta})..."
        )
        res = solver.solve_ails_pr(
            time_limit=args.time_limit,
            mip_time_limit=min(args.mip_time_limit, 1.5),
            alpha_rel=0.25,
            beta_dist=args.beta,
            verbose=not args.quiet,
        )
        print(f"\n=== Resultado Final A-ILS-PR ({inst_name}) ===")
        print(f"  Ciclos ILS realizados:     {res['iterations']}")
        print(f"  Reinícios Elite-MIP:       {res['mip_restarts']}")
        print(f"  Chamadas Path Relinking:   {res['pr_calls']}")
        print(f"  Tempo total:               {res['runtime']:.2f}s")
    else:
        solver = TATSPSolver(inst_path, seed=args.seed)
        print(
            f"Instância: {inst_name} | Nós: {solver.n} | Arcos: {solver.m} | Relações: {solver.r}"
        )

        if args.method == "grasp":
            print(
                f"Executando GRASP (construção={args.construction}, alpha={args.alpha}, beta={args.beta}, "
                f"vizinhanças={args.neighborhoods}, tempo={args.time_limit}s, mip={args.mip_time_limit}s)..."
            )
            res = solver.grasp(
                time_limit=args.time_limit,
                mip_time_limit=args.mip_time_limit,
                alpha=args.alpha,
                beta=args.beta,
                construction=args.construction,
                neighborhoods=args.neighborhoods,
                max_iterations=args.max_iterations,
                verbose=not args.quiet,
            )
            print(f"\n=== Resultado Final GRASP ({inst_name}) ===")
            print(f"  Iterações realizadas:      {res['iterations']} (viáveis: {res['feasible_constructions']})")
            print(f"  Tempo total:               {res['runtime']:.2f}s")
        else:
            default_beta = args.beta if args.method != "mip_beta" or args.beta != 3.0 else 1.5
            print(
                f"Executando Construção '{args.method}' ({args.trials} tentativas, "
                f"alpha={args.alpha}, beta={default_beta})..."
            )
            res = solver.run_construction(
                method=args.method,
                n_trials=args.trials,
                alpha=args.alpha,
                beta=default_beta,
                mip_time_limit=args.mip_time_limit,
            )
            print(f"\n=== Resultado Construção ({inst_name}) ===")
            print(f"  Sucessos:                  {res['successes']} / {res['trials']}")
            print(f"  Tempo total:               {res['runtime']:.2f}s")

    if res["found"] and res["tour"] is not None:
        verified = solver.evaluate_tour(res["tour"])
        valid = math.isfinite(verified) and abs(verified - res["cost"]) < 1e-4
        print(f"  Custo da melhor rota:      {res['cost']:.2f} (Ciclo válido: {valid})")
        if inst_name in bks_map:
            bks = bks_map[inst_name]
            gap = ((res["cost"] - bks) / bks) * 100.0
            print(f"  Best Known Cost (artigo):  {bks:.2f}")
            print(f"  Gap em relação ao BKS:     {gap:+.2f}%")
        print(f"  Rota:                      {','.join(map(str, res['tour']))}")
    else:
        print("  Nenhuma rota hamiltoniana viável foi encontrada.")

    solver.close()


if __name__ == "__main__":
    main()

