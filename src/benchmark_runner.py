# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 2 (DCE770 - Heurísticas e Metaheurísticas)
# Executor automatizado de experimentos para reprodução e comparação com as tabelas do artigo

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import statistics
import time

from grasp_tatsp import TATSPSolver
from solver_mip import solve_exact_tatsp_mip


def load_bks(project_root: str) -> dict[str, float]:
    bks = {}
    for fname in ("competition_solutions.csv", "rg_mip_baseline.csv"):
        path = os.path.join(project_root, "instancias", fname)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("cost") and math.isfinite(float(row["cost"])):
                        bks[row["instance_name"].strip()] = float(row["cost"])
    return bks


def natural_sort_key(path: str):
    base = os.path.splitext(os.path.basename(path))[0]
    digits = "".join(ch if ch.isdigit() else " " for ch in base).split()
    return (base.rstrip("0123456789"), int(digits[-1]) if digits else 0, base)


def list_dataset_instances(project_root: str, dataset: str, limit: int | None = None) -> list[str]:
    folder = os.path.join(project_root, "instancias", dataset)
    for gz_path in glob.glob(os.path.join(folder, "*.txt.gz")):
        txt_path = gz_path[:-3]
        if not os.path.exists(txt_path):
            import gzip
            import shutil
            with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
    files = sorted(glob.glob(os.path.join(folder, "*.txt")), key=natural_sort_key)
    if limit is None or limit <= 0 or limit >= len(files):
        return files

    if dataset == "RG":
        # Amostragem estratificada cobrindo os 12 estratos (cenário x n) da Tabela 2 do artigo
        strata: dict[tuple[str, int], list[tuple[int, str]]] = {}
        for fpath in files:
            parts = os.path.splitext(os.path.basename(fpath))[0].split("_")
            # Formato: <scenario>_n_<nodes>_r_<rels>_<idx>
            scen = parts[0]
            n_val = int(parts[2])
            r_val = int(parts[4])
            strata.setdefault((scen, n_val), []).append((r_val, fpath))
        ordered_keys = sorted(strata.keys())
        for k in ordered_keys:
            strata[k].sort(key=lambda x: (x[0], x[1]))

        selected: list[str] = []
        round_idx = 0
        while len(selected) < limit:
            added_any = False
            for k in ordered_keys:
                bucket = strata[k]
                if round_idx < len(bucket):
                    # Intercala instâncias de menor e maior densidade de relações
                    pick_idx = (round_idx * len(bucket)) // max(1, (limit + len(ordered_keys) - 1) // len(ordered_keys))
                    pick_idx = min(pick_idx, len(bucket) - 1)
                    cand = bucket[pick_idx][1]
                    if cand in selected:
                        for _, alt in bucket:
                            if alt not in selected:
                                cand = alt
                                break
                    if cand not in selected:
                        selected.append(cand)
                        added_any = True
                        if len(selected) >= limit:
                            break
            if not added_any:
                break
            round_idx += 1
        return selected

    # Para C1 e C2 com --limit, seleciona índices uniformemente espaçados do menor ao maior grafo
    indices = [round(i * (len(files) - 1) / (limit - 1)) for i in range(limit)] if limit > 1 else [0]
    seen_idx = set()
    spaced = []
    for idx in indices:
        while idx in seen_idx and idx + 1 < len(files):
            idx += 1
        if idx not in seen_idx:
            seen_idx.add(idx)
            spaced.append(files[idx])
    return spaced


def summarize_and_print(rows: list[dict], title: str) -> None:
    print(f"\n================ {title} ================")
    by_cfg: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_cfg.setdefault((r["dataset"], r["config"]), []).append(r)

    print(f"{'Dataset':<8} | {'Configuração':<26} | {'Gap (%) Média ± DP':<22} | {'Tempo (s)':<14} | {'Sucesso':<8}")
    print("-" * 88)
    for (ds, cfg), items in by_cfg.items():
        total = len(items)
        succ = sum(1 for x in items if x["success"] == 1)
        succ_rate = succ / total if total else 0.0
        gaps = [x["gap_pct"] for x in items if x["gap_pct"] is not None and math.isfinite(x["gap_pct"])]
        times = [x["runtime_s"] for x in items]

        if gaps:
            g_mean = statistics.mean(gaps)
            g_std = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
            gap_str = f"{g_mean:6.2f} ± {g_std:5.2f}"
        else:
            gap_str = "       -      "

        t_mean = statistics.mean(times) if times else 0.0
        t_std = statistics.stdev(times) if len(times) > 1 else 0.0
        time_str = f"{t_mean:5.2f} ± {t_std:4.2f}"
        print(f"{ds:<8} | {cfg:<26} | {gap_str:<22} | {time_str:<14} | {succ_rate:6.2f}")


def save_csv(rows: list[dict], out_path: str, verbose: bool = True) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if verbose:
        print(f"\nResultados detalhados salvos em: {out_path}")


def run_suite(args: argparse.Namespace) -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bks_map = load_bks(project_root)
    rows: list[dict] = []
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_csv = (
        os.path.join(project_root, args.output)
        if getattr(args, "output", None)
        else os.path.join(project_root, "resultados", f"{args.suite}_{ts}.csv")
    )

    for ds in args.datasets:
        inst_files = list_dataset_instances(project_root, ds, args.limit)
        if not inst_files:
            print(f"Aviso: nenhuma instância encontrada para o conjunto {ds}.")
            continue

        if args.suite == "rg_baseline":
            # Gera linha de base exata MIP (Apêndice A, 60s) para instâncias sintéticas RG
            baseline_rows = []
            for idx, fpath in enumerate(inst_files, 1):
                iname = os.path.splitext(os.path.basename(fpath))[0]
                res = solve_exact_tatsp_mip(fpath, time_limit=args.time_limit)
                print(
                    f"[{ds} {idx}/{len(inst_files)}] {iname}: custo={res['cost']:.2f}, "
                    f"dual={res['dual_bound']:.2f}, gap_mip={res['mip_gap_pct']:.2f}%, t={res['runtime']:.2f}s"
                )
                baseline_rows.append(
                    {
                        "instance_name": iname,
                        "cost": res["cost"],
                        "dual_bound": res["dual_bound"],
                        "mip_gap_pct": res["mip_gap_pct"],
                        "runtime_s": round(res["runtime"], 4),
                        "tour": ",".join(map(str, res["tour"])),
                    }
                )
            out_base = os.path.join(project_root, "instancias", "rg_mip_baseline.csv")
            save_csv(baseline_rows, out_base)
            return

        for idx, fpath in enumerate(inst_files, 1):
            iname = os.path.splitext(os.path.basename(fpath))[0]
            ref_cost = bks_map.get(iname)
            solver = TATSPSolver(fpath, seed=args.seed)

            if args.suite == "construction":
                # Reproduz Tabela 5 do artigo (10 tentativas p/ SRC e RGC; 1 chamada MIP c/ pool de 2s)
                configs = [
                    ("SRC", "src", 10, 0.1, 1.5),
                    ("RGC (alpha=0.1)", "rgc", 10, 0.1, 1.5),
                    ("MIP alpha-Rand(0.1)", "mip_alpha", 1, 0.1, 1.5),
                    ("MIP beta-Rand(1.5)", "mip_beta", 1, 0.1, 1.5),
                    ("MIP Bias(0.1, 3.0)", "mip_bias", 1, 0.1, 3.0),
                ]
                for label, m_name, trials, a_val, b_val in configs:
                    res = solver.run_construction(
                        method=m_name,
                        n_trials=trials,
                        alpha=a_val,
                        beta=b_val,
                        mip_time_limit=args.mip_time_limit,
                    )
                    avg_trial_time = res["runtime"] / trials
                    gap = (
                        ((res["cost"] - ref_cost) / ref_cost) * 100.0
                        if (res["found"] and ref_cost)
                        else None
                    )
                    print(
                        f"[{ds} {idx}/{len(inst_files)}] {iname} | {label:<20} -> "
                        f"custo={res['cost']:.2f}, gap={f'{gap:.2f}%' if gap is not None else 'N/A'}, t={avg_trial_time:.2f}s"
                    )
                    rows.append(
                        {
                            "dataset": ds,
                            "instance": iname,
                            "nodes": solver.n,
                            "arcs": solver.m,
                            "relations": solver.r,
                            "config": label,
                            "cost": round(res["cost"], 4) if res["found"] else float("inf"),
                            "bks": ref_cost,
                            "gap_pct": round(gap, 4) if gap is not None else None,
                            "runtime_s": round(avg_trial_time, 4),
                            "success": 1 if res["found"] else 0,
                        }
                    )

            elif args.suite == "grasp":
                # Executa apenas o GRASP completo (Tabela 6, linha principal)
                res = solver.grasp(
                    time_limit=args.time_limit,
                    mip_time_limit=args.mip_time_limit,
                    alpha=0.1,
                    beta=3.0,
                    construction="mip_bias",
                    neighborhoods=("TwoOpt", "SwapTwo", "Relocate"),
                )
                gap = (
                    ((res["cost"] - ref_cost) / ref_cost) * 100.0
                    if (res["found"] and ref_cost)
                    else None
                )
                print(
                    f"[{ds} {idx}/{len(inst_files)}] {iname} | GRASP -> "
                    f"iters={res['iterations']}, custo={res['cost']:.2f}, "
                    f"gap={f'{gap:+.2f}%' if gap is not None else 'N/A'}, t={res['runtime']:.2f}s"
                )
                rows.append(
                    {
                        "dataset": ds,
                        "instance": iname,
                        "nodes": solver.n,
                        "arcs": solver.m,
                        "relations": solver.r,
                        "config": "GRASP",
                        "iterations": res["iterations"],
                        "cost": round(res["cost"], 4) if res["found"] else float("inf"),
                        "bks": ref_cost,
                        "gap_pct": round(gap, 4) if gap is not None else None,
                        "runtime_s": round(res["runtime"], 4),
                        "success": 1 if res["found"] else 0,
                    }
                )

            elif args.suite == "ablation":
                # Reproduz Tabela 6 completa do artigo (GRASP completo + estudo de ablação dos 3 operadores)
                ablation_cfgs = [
                    ("GRASP", ("TwoOpt", "SwapTwo", "Relocate")),
                    ("w/o Relocate", ("TwoOpt", "SwapTwo")),
                    ("w/o SwapTwo", ("TwoOpt", "Relocate")),
                    ("w/o TwoOpt", ("SwapTwo", "Relocate")),
                ]
                for label, nhs in ablation_cfgs:
                    res = solver.grasp(
                        time_limit=args.time_limit,
                        mip_time_limit=args.mip_time_limit,
                        alpha=0.1,
                        beta=3.0,
                        construction="mip_bias",
                        neighborhoods=nhs,
                    )
                    gap = (
                        ((res["cost"] - ref_cost) / ref_cost) * 100.0
                        if (res["found"] and ref_cost)
                        else None
                    )
                    print(
                        f"[{ds} {idx}/{len(inst_files)}] {iname} | {label:<14} -> "
                        f"iters={res['iterations']}, custo={res['cost']:.2f}, "
                        f"gap={f'{gap:+.2f}%' if gap is not None else 'N/A'}"
                    )
                    rows.append(
                        {
                            "dataset": ds,
                            "instance": iname,
                            "nodes": solver.n,
                            "arcs": solver.m,
                            "relations": solver.r,
                            "config": label,
                            "iterations": res["iterations"],
                            "cost": round(res["cost"], 4) if res["found"] else float("inf"),
                            "bks": ref_cost,
                            "gap_pct": round(gap, 4) if gap is not None else None,
                            "runtime_s": round(res["runtime"], 4),
                            "success": 1 if res["found"] else 0,
                        }
                    )

            solver.close()
            save_csv(rows, out_csv, verbose=False)

    summarize_and_print(rows, f"Resumo da Bateria '{args.suite}'")
    save_csv(rows, out_csv, verbose=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executor de experimentos comparativos para o TA-TSP (Tabelas 2, 5 e 6 do artigo)"
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=["construction", "grasp", "ablation", "rg_baseline"],
        help="Bateria experimental a executar",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["C1", "C2"],
        choices=["RG", "C1", "C2"],
        help="Conjuntos de instâncias a avaliar (padrão: C1 C2)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60.0,
        help="Orçamento de tempo por instância no GRASP/MIP (padrão oficial do artigo: 60.0s)",
    )
    parser.add_argument(
        "--mip-time-limit",
        type=float,
        default=2.0,
        help="Limite de tempo do subproblema MIP construtivo (padrão oficial do artigo: 2.0s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade de instâncias por dataset (amostragem estratificada/espaçada)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Caminho relativo opcional para o arquivo CSV de saída",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória base (padrão: 42)")

    args = parser.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()

