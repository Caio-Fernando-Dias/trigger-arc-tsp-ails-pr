# Caio Fernando Dias - 2020.1.08.046
# Trabalho Final - Etapa 3 (DCE770 - Heurísticas e Metaheurísticas)
# Suíte Experimental e Análise Estatística Comparativa:
# GRASP (Salvà Soler & de Lambertye, 2025) vs. A-ILS-PR (Heurística Própria)

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
import numpy as np
from scipy import stats

from grasp_tatsp import TATSPSolver
from ails_pr_tatsp import AILSPRSolver
from benchmark_runner import load_bks, list_dataset_instances

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
RES_DIR = os.path.join(PROJECT_ROOT, "resultados")
GRAF_DIR = os.path.join(PROJECT_ROOT, "graficos")

FULL_JSON = os.path.join(RES_DIR, "etapa3_full.json")
FULL_CSV = os.path.join(RES_DIR, "etapa3_full.csv")
SEEDS_JSON = os.path.join(RES_DIR, "etapa3_seeds.json")
SEEDS_CSV = os.path.join(RES_DIR, "etapa3_seeds.csv")
ANALISE_JSON = os.path.join(RES_DIR, "etapa3_analise.json")

SEED_INSTANCES = [
    ("C1", "grf9.txt"),
    ("C1", "grf15.txt"),
    ("C1", "grf18.txt"),
    ("C2", "grf114.txt"),
    ("C2", "grf127.txt"),
    ("C2", "grf134.txt"),
]
SEEDS_LIST = [11, 22, 33, 44, 55]


def _get_rg_baseline_instances() -> list[str]:
    csv_path = os.path.join(PROJECT_ROOT, "instancias", "rg_mip_baseline.csv")
    names = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(os.path.join(PROJECT_ROOT, "instancias", "RG", row["instance_name"].strip() + ".txt"))
    return names


def _build_full_instance_list() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for ds in ("C1", "C2"):
        for fpath in list_dataset_instances(PROJECT_ROOT, ds, limit=None):
            items.append((ds, fpath))
    for fpath in _get_rg_baseline_instances():
        items.append(("RG", fpath))
    return items


def run_paired_instance(
    ds: str, fpath: str, bks_map: dict[str, float], time_limit: float, seed: int
) -> list[dict]:
    iname = os.path.splitext(os.path.basename(fpath))[0]
    ref_cost = bks_map.get(iname)
    records = []

    # 1. GRASP (Etapa 2 - Literatura)
    s_grasp = TATSPSolver(fpath, seed=seed)
    r_grasp = s_grasp.grasp(
        time_limit=time_limit,
        mip_time_limit=min(2.0, time_limit * 0.2),
        alpha=0.1,
        beta=3.0,
        construction="mip_bias",
        neighborhoods=("TwoOpt", "SwapTwo", "Relocate"),
    )
    c_grasp = s_grasp.evaluate_tour(r_grasp["tour"]) if r_grasp["found"] else float("inf")
    valid_grasp = bool(r_grasp["found"] and math.isfinite(c_grasp) and abs(c_grasp - r_grasp["cost"]) < 1e-4)
    n_val, m_val, r_val = s_grasp.n, s_grasp.m, s_grasp.r
    s_grasp.close()

    gap_grasp = ((c_grasp - ref_cost) / ref_cost * 100.0) if (valid_grasp and ref_cost) else None
    records.append({
        "dataset": ds,
        "instance": iname,
        "nodes": n_val,
        "arcs": m_val,
        "relations": r_val,
        "algorithm": "GRASP",
        "seed": seed,
        "cost": round(c_grasp, 4) if valid_grasp else None,
        "bks": ref_cost,
        "gap_pct": round(gap_grasp, 4) if gap_grasp is not None else None,
        "iterations": r_grasp["iterations"],
        "mip_restarts": r_grasp["feasible_constructions"],
        "pr_calls": 0,
        "runtime_s": round(r_grasp["runtime"], 4),
        "valid": valid_grasp,
        "history": [(int(it), round(float(t), 4), round(float(c), 4)) for it, t, c in r_grasp["history"]],
    })

    # 2. A-ILS-PR (Etapa 3 - Heurística Própria)
    s_ails = AILSPRSolver(fpath, seed=seed)
    r_ails = s_ails.solve_ails_pr(
        time_limit=time_limit,
        mip_time_limit=min(1.5, time_limit * 0.2),
        alpha_rel=0.25,
        beta_dist=3.0,
    )
    c_ails = s_ails.evaluate_tour(r_ails["tour"]) if r_ails["found"] else float("inf")
    valid_ails = bool(r_ails["found"] and math.isfinite(c_ails) and abs(c_ails - r_ails["cost"]) < 1e-4)
    s_ails.close()

    gap_ails = ((c_ails - ref_cost) / ref_cost * 100.0) if (valid_ails and ref_cost) else None
    records.append({
        "dataset": ds,
        "instance": iname,
        "nodes": n_val,
        "arcs": m_val,
        "relations": r_val,
        "algorithm": "A-ILS-PR",
        "seed": seed,
        "cost": round(c_ails, 4) if valid_ails else None,
        "bks": ref_cost,
        "gap_pct": round(gap_ails, 4) if gap_ails is not None else None,
        "iterations": r_ails["iterations"],
        "mip_restarts": r_ails["mip_restarts"],
        "pr_calls": r_ails["pr_calls"],
        "runtime_s": round(r_ails["runtime"], 4),
        "valid": valid_ails,
        "history": [(int(it), round(float(t), 4), round(float(c), 4)) for it, t, c in r_ails["history"]],
    })

    return records


def _write_csv(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not records:
        return
    cols = [k for k in records[0].keys() if k != "history"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({c: r[c] for c in cols})


def run_full_suite(time_limit: float = 15.0, seed: int = 42, resume: bool = False) -> list[dict]:
    os.makedirs(RES_DIR, exist_ok=True)
    bks_map = load_bks(PROJECT_ROOT)
    items = _build_full_instance_list()

    records: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if resume and os.path.exists(FULL_JSON):
        with open(FULL_JSON, "r", encoding="utf-8") as f:
            records = json.load(f)
        counts: dict[tuple[str, str], int] = {}
        for r in records:
            key = (r["dataset"], r["instance"])
            counts[key] = counts.get(key, 0) + 1
        done_keys = {k for k, v in counts.items() if v == 2}
        records = [r for r in records if (r["dataset"], r["instance"]) in done_keys]
        if done_keys:
            print(f"[Resume] {len(done_keys)}/{len(items)} instâncias reaproveitadas.")

    total = len(items)
    t0 = time.perf_counter()
    session_done = 0

    for idx, (ds, fpath) in enumerate(items, 1):
        iname = os.path.splitext(os.path.basename(fpath))[0]
        if (ds, iname) in done_keys:
            continue
        recs = run_paired_instance(ds, fpath, bks_map, time_limit=time_limit, seed=seed)
        records.extend(recs)
        session_done += 1
        el = time.perf_counter() - t0
        rem_items = total - idx
        eta = (el / session_done) * rem_items / 60.0
        rg, ra = recs[0], recs[1]
        print(
            f"[{idx:02d}/{total}] {ds}/{iname:22s} | "
            f"GRASP={rg['cost']} ({rg['gap_pct']:+.2f}%) | "
            f"A-ILS-PR={ra['cost']} ({ra['gap_pct']:+.2f}%, it={ra['iterations']}, pr={ra['pr_calls']}) | "
            f"ETA={eta:.1f}m"
        )
        with open(FULL_JSON, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        _write_csv(FULL_CSV, records)

    return records


def run_seeds_suite(time_limit: float = 15.0, resume: bool = False) -> list[dict]:
    os.makedirs(RES_DIR, exist_ok=True)
    bks_map = load_bks(PROJECT_ROOT)
    pairs = [
        (ds, os.path.join(PROJECT_ROOT, "instancias", ds, fname), s)
        for ds, fname in SEED_INSTANCES
        for s in SEEDS_LIST
    ]

    records: list[dict] = []
    done_keys: set[tuple[str, str, int]] = set()
    if resume and os.path.exists(SEEDS_JSON):
        with open(SEEDS_JSON, "r", encoding="utf-8") as f:
            records = json.load(f)
        counts: dict[tuple[str, str, int], int] = {}
        for r in records:
            k = (r["dataset"], r["instance"], r["seed"])
            counts[k] = counts.get(k, 0) + 1
        done_keys = {k for k, v in counts.items() if v == 2}
        records = [r for r in records if (r["dataset"], r["instance"], r["seed"]) in done_keys]

    total = len(pairs)
    t0 = time.perf_counter()
    session_done = 0

    for idx, (ds, fpath, seed) in enumerate(pairs, 1):
        iname = os.path.splitext(os.path.basename(fpath))[0]
        if (ds, iname, seed) in done_keys:
            continue
        recs = run_paired_instance(ds, fpath, bks_map, time_limit=time_limit, seed=seed)
        records.extend(recs)
        session_done += 1
        el = time.perf_counter() - t0
        eta = (el / session_done) * (total - idx) / 60.0
        rg, ra = recs[0], recs[1]
        print(
            f"[Seed {idx:02d}/{total}] {ds}/{iname} (s={seed}) | "
            f"GRASP={rg['cost']} ({rg['gap_pct']:+.2f}%) | "
            f"A-ILS-PR={ra['cost']} ({ra['gap_pct']:+.2f}%) | ETA={eta:.1f}m"
        )
        with open(SEEDS_JSON, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        _write_csv(SEEDS_CSV, records)

    return records


def _wilcoxon_stats(costs_grasp: list[float], costs_ails: list[float]) -> dict:
    """
    Teste pareado bilateral de Wilcoxon signed-rank sobre os custos (minimização):
    diff_j = Cost(A-ILS-PR) - Cost(GRASP). Valores negativos favorecem A-ILS-PR.
    """
    diffs = [a - g for g, a in zip(costs_grasp, costs_ails)]
    wins_ails = sum(1 for d in diffs if d < -1e-6)
    ties = sum(1 for d in diffs if abs(d) <= 1e-6)
    wins_grasp = sum(1 for d in diffs if d > 1e-6)

    non_zero = [d for d in diffs if abs(d) > 1e-6]
    if len(non_zero) == 0:
        return {"n": len(diffs), "n_nonzero": 0, "wins_ails": 0, "ties": ties, "wins_grasp": 0, "W": 0.0, "p_value": 1.0}

    res = stats.wilcoxon(non_zero, alternative="two-sided", method="auto")
    # Também calcula W+ e W- explicitamente para tabela no relatório
    ranks = stats.rankdata([abs(d) for d in non_zero])
    w_plus = float(sum(r for d, r in zip(non_zero, ranks) if d > 0))
    w_minus = float(sum(r for d, r in zip(non_zero, ranks) if d < 0))
    return {
        "n": len(diffs),
        "n_nonzero": len(non_zero),
        "wins_ails": wins_ails,
        "ties": ties,
        "wins_grasp": wins_grasp,
        "W_plus_grasp": round(w_plus, 2),
        "W_minus_ails": round(w_minus, 2),
        "W": round(float(res.statistic), 2),
        "p_value": float(res.pvalue),
    }


def _describe_gaps(gaps: list[float]) -> dict:
    arr = np.asarray(gaps, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": len(gaps),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "median": round(float(med), 4),
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "iqr": round(float(q3 - q1), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def analyze_results(full_records: list[dict], seeds_records: list[dict] | None = None) -> dict:
    by_pair: dict[tuple[str, str], dict[str, dict]] = {}
    for r in full_records:
        by_pair.setdefault((r["dataset"], r["instance"]), {})[r["algorithm"]] = r

    paired_rows = []
    for (ds, iname), algs in by_pair.items():
        if "GRASP" in algs and "A-ILS-PR" in algs:
            rg, ra = algs["GRASP"], algs["A-ILS-PR"]
            diff_cost = (ra["cost"] - rg["cost"]) if (ra["valid"] and rg["valid"]) else None
            diff_gap = (ra["gap_pct"] - rg["gap_pct"]) if (ra["gap_pct"] is not None and rg["gap_pct"] is not None) else None
            paired_rows.append({
                "dataset": ds,
                "instance": iname,
                "nodes": rg["nodes"],
                "arcs": rg["arcs"],
                "relations": rg["relations"],
                "bks": rg["bks"],
                "grasp_cost": rg["cost"],
                "grasp_gap": rg["gap_pct"],
                "grasp_iters": rg["iterations"],
                "ails_cost": ra["cost"],
                "ails_gap": ra["gap_pct"],
                "ails_iters": ra["iterations"],
                "ails_mip": ra["mip_restarts"],
                "ails_pr": ra["pr_calls"],
                "diff_cost": round(diff_cost, 4) if diff_cost is not None else None,
                "diff_gap_pp": round(diff_gap, 4) if diff_gap is not None else None,
            })

    # Estatísticas globais e por dataset
    datasets_summary = {}
    for label, subset in [
        ("ALL", paired_rows),
        ("C1", [r for r in paired_rows if r["dataset"] == "C1"]),
        ("C2", [r for r in paired_rows if r["dataset"] == "C2"]),
        ("RG", [r for r in paired_rows if r["dataset"] == "RG"]),
    ]:
        if not subset:
            continue
        g_gaps = [r["grasp_gap"] for r in subset if r["grasp_gap"] is not None]
        a_gaps = [r["ails_gap"] for r in subset if r["ails_gap"] is not None]
        g_costs = [r["grasp_cost"] for r in subset if r["grasp_cost"] is not None and r["ails_cost"] is not None]
        a_costs = [r["ails_cost"] for r in subset if r["grasp_cost"] is not None and r["ails_cost"] is not None]
        datasets_summary[label] = {
            "grasp_gap_stats": _describe_gaps(g_gaps),
            "ails_gap_stats": _describe_gaps(a_gaps),
            "wilcoxon_cost": _wilcoxon_stats(g_costs, a_costs),
            "wilcoxon_gap": _wilcoxon_stats(g_gaps, a_gaps),
            "beats_or_ties_bks_grasp": sum(1 for g in g_gaps if g <= 1e-6),
            "beats_or_ties_bks_ails": sum(1 for g in a_gaps if g <= 1e-6),
            "strictly_beats_bks_ails": sum(1 for g in a_gaps if g < -1e-6),
        }

    # Análise das 5 sementes nas 6 instâncias grandes
    seeds_summary = {}
    if seeds_records:
        by_inst: dict[str, dict[str, list[dict]]] = {}
        for r in seeds_records:
            by_inst.setdefault(r["instance"], {}).setdefault(r["algorithm"], []).append(r)

        for _, fname in SEED_INSTANCES:
            iname = fname.replace(".txt", "")
            if iname not in by_inst:
                continue
            algs_d = by_inst[iname]
            g_recs = algs_d.get("GRASP", [])
            a_recs = algs_d.get("A-ILS-PR", [])
            g_gaps = [r["gap_pct"] for r in g_recs if r["gap_pct"] is not None]
            a_gaps = [r["gap_pct"] for r in a_recs if r["gap_pct"] is not None]
            g_costs = [r["cost"] for r in g_recs if r["cost"] is not None]
            a_costs = [r["cost"] for r in a_recs if r["cost"] is not None]

            # Perfil anytime (média do gap % nos tempos t = 1, 2, 4, 8, 12, 15s)
            cutoffs = [1.0, 2.0, 4.0, 8.0, 12.0, 15.0]
            curves = {}
            for alg_name, recs in [("GRASP", g_recs), ("A-ILS-PR", a_recs)]:
                pts = []
                for tc in cutoffs:
                    vals = []
                    for r in recs:
                        bks_v = r["bks"]
                        best_at_t = None
                        for _, t_v, c_v in r.get("history", []):
                            if t_v <= tc and (best_at_t is None or c_v < best_at_t):
                                best_at_t = c_v
                        if best_at_t is None and r.get("history"):
                            # Antes da 1ª solução viável
                            best_at_t = None
                        if best_at_t is not None and bks_v:
                            vals.append((best_at_t - bks_v) / bks_v * 100.0)
                    pts.append({
                        "time": tc,
                        "mean_gap_pct": round(float(np.mean(vals)), 4) if vals else None,
                        "found_frac": round(len(vals) / max(1, len(recs)), 2),
                    })
                curves[alg_name] = pts

            seeds_summary[iname] = {
                "bks": g_recs[0]["bks"] if g_recs else None,
                "grasp_cost": _describe_gaps(g_costs),
                "ails_cost": _describe_gaps(a_costs),
                "grasp_gap": _describe_gaps(g_gaps),
                "ails_gap": _describe_gaps(a_gaps),
                "anytime_curves": curves,
            }

    return {
        "n_paired_instances": len(paired_rows),
        "datasets_summary": datasets_summary,
        "paired_instances": paired_rows,
        "seeds_summary": seeds_summary,
    }


# ---------------------------------------------------------------------------
# Gráficos SVG
# ---------------------------------------------------------------------------

def _render_gap_bar_svg(rows: list[dict], title: str, subtitle: str, out_path: str):
    w, h = 1040, 440
    ml, mr, mt, mb = 68, 28, 66, 95
    pw = w - ml - mr
    ph = h - mt - mb

    all_vals = [r["grasp_gap"] for r in rows if r["grasp_gap"] is not None] + [r["ails_gap"] for r in rows if r["ails_gap"] is not None]
    y_min = min(-2.0, math.floor(min(all_vals) - 0.5)) if all_vals else -2.0
    y_max = max(3.0, math.ceil(max(all_vals) + 0.5)) if all_vals else 5.0

    def y_px(val: float) -> float:
        return mt + ph - ((val - y_min) / (y_max - y_min)) * ph

    y_zero = y_px(0.0)
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff; font-family: sans-serif;">',
        f'  <text x="{w/2:.1f}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">{title}</text>',
        f'  <text x="{w/2:.1f}" y="44" text-anchor="middle" font-size="11" fill="#64748b">{subtitle}</text>',
    ]

    step = 1.0 if (y_max - y_min) <= 10 else 2.0
    t_val = math.ceil(y_min)
    while t_val <= y_max:
        yy = y_px(t_val)
        col = "#0f172a" if abs(t_val) < 1e-6 else "#e2e8f0"
        sw = "1.4" if abs(t_val) < 1e-6 else "1"
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        elems.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{t_val:+.0f}%</text>')
        t_val += step

    gw = pw / max(1, len(rows))
    bw = min(14.0, gw * 0.36)
    for idx, r in enumerate(rows):
        cx = ml + (idx + 0.5) * gw
        lbl = r["instance"].replace("grf", "g")
        elems.append(f'<text x="{cx:.1f}" y="{mt+ph+14}" text-anchor="end" font-size="9.5" fill="#1e293b" transform="rotate(-40, {cx:.1f}, {mt+ph+14})">{lbl}</text>')
        for alg_k, col, dx in [("grasp_gap", "#64748b", -bw - 1), ("ails_gap", "#2563eb", 1)]:
            val = r[alg_k]
            if val is None:
                continue
            y_v = y_px(val)
            top = min(y_v, y_zero)
            bh = max(1.5, abs(y_v - y_zero))
            elems.append(f'<rect x="{cx+dx:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="1.5"><title>{r["instance"]}: {val:+.2f}%</title></rect>')

    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#475569" stroke-width="1.3"/>')
    elems.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90, 18, {mt+ph/2:.1f})">Gap (%) vs. BKS (menor é melhor)</text>')
    elems.append(f'<rect x="{ml}" y="{h-22}" width="12" height="12" fill="#64748b" rx="2"/><text x="{ml+18}" y="{h-12}" font-size="12" fill="#1e293b">GRASP (Etapa 2 — Literatura)</text>')
    elems.append(f'<rect x="{ml+240}" y="{h-22}" width="12" height="12" fill="#2563eb" rx="2"/><text x="{ml+258}" y="{h-12}" font-size="12" fill="#1e293b">A-ILS-PR (Etapa 3 — Heurística Própria)</text>')
    elems.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(elems))


def _render_summary_sets_svg(analysis: dict, out_path: str):
    w, h = 920, 390
    ml, mr, mt, mb = 70, 30, 65, 80
    pw = w - ml - mr
    ph = h - mt - mb
    ds_keys = [("C1", "C1 (21 inst.)"), ("C2", "C2 (34 inst.)"), ("RG", "RG (12 inst.)"), ("ALL", "Global (67 inst.)")]
    summ = analysis["datasets_summary"]
    y_min, y_max = -2.6, 3.0

    def y_px(v: float) -> float:
        cl = max(y_min, min(y_max, v))
        return mt + ph - ((cl - y_min) / (y_max - y_min)) * ph

    y_zero = y_px(0.0)
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff; font-family: sans-serif;">',
        f'  <text x="{w/2:.1f}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Gap Médio (%) e Mediana por Conjunto de Instâncias (15 s pareado)</text>',
        f'  <text x="{w/2:.1f}" y="44" text-anchor="middle" font-size="11" fill="#64748b">Valores negativos indicam superação do BKS / referência exata oficial</text>',
    ]
    for tick in [-2, -1, 0, 1, 2, 3]:
        yy = y_px(tick)
        col = "#0f172a" if tick == 0 else "#e2e8f0"
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"/>')
        elems.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tick:+.0f}%</text>')

    gw = pw / len(ds_keys)
    bw = 36.0
    for idx, (k, lbl) in enumerate(ds_keys):
        if k not in summ:
            continue
        cx = ml + (idx + 0.5) * gw
        p_val = summ[k]["wilcoxon_cost"]["p_value"]
        elems.append(f'<text x="{cx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#1e293b">{lbl}</text>')
        elems.append(f'<text x="{cx:.1f}" y="{mt+ph+34}" text-anchor="middle" font-size="10" fill="#475569">Wilcoxon p = {p_val:.2e}</text>')

        for key_g, col, dx in [("grasp_gap_stats", "#64748b", -bw - 4), ("ails_gap_stats", "#2563eb", 4)]:
            mean_v = summ[k][key_g]["mean"]
            med_v = summ[k][key_g]["median"]
            yy = y_px(mean_v)
            top = min(yy, y_zero)
            bh = max(2.0, abs(yy - y_zero))
            elems.append(f'<rect x="{cx+dx:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            lbl_y = top - 5 if mean_v >= 0 else top + bh + 12
            elems.append(f'<text x="{cx+dx+bw/2:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-size="10" font-weight="bold" fill="#0f172a">{mean_v:+.2f}%</text>')
            ymed = y_px(med_v)
            elems.append(f'<circle cx="{cx+dx+bw/2:.1f}" cy="{ymed:.1f}" r="4" fill="#f59e0b" stroke="#0f172a" stroke-width="1"/>')

    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#475569" stroke-width="1.3"/>')
    elems.append(f'<rect x="{ml}" y="{h-22}" width="12" height="12" fill="#64748b" rx="2"/><text x="{ml+18}" y="{h-12}" font-size="12" fill="#1e293b">GRASP — Média</text>')
    elems.append(f'<rect x="{ml+160}" y="{h-22}" width="12" height="12" fill="#2563eb" rx="2"/><text x="{ml+178}" y="{h-12}" font-size="12" fill="#1e293b">A-ILS-PR — Média</text>')
    elems.append(f'<circle cx="{ml+340}" cy="{h-16}" r="4.5" fill="#f59e0b" stroke="#0f172a" stroke-width="1"/><text x="{ml+352}" y="{h-12}" font-size="12" fill="#1e293b">Mediana</text>')
    elems.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(elems))


def _render_convergence_svg(analysis: dict, out_path: str):
    seeds_sum = analysis.get("seeds_summary", {})
    panels = ["grf9", "grf15", "grf134"]
    panels = [p for p in panels if p in seeds_sum]
    if not panels:
        return

    w, h = 960, 350
    pw, ph = 265, 200
    gap = 35
    ml, mt = 60, 70
    y_min, y_max = -2.0, 6.0

    def y_px(v: float) -> float:
        cl = max(y_min, min(y_max, v))
        return mt + ph - ((cl - y_min) / (y_max - y_min)) * ph

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff; font-family: sans-serif;">',
        f'  <text x="{w/2:.1f}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="#0f172a">Convergência Temporal Média (5 Sementes): GRASP vs. A-ILS-PR</text>',
        f'  <text x="{w/2:.1f}" y="44" text-anchor="middle" font-size="11" fill="#64748b">Evolução do Gap (%) médio em relação ao BKS ao longo de 15 s (linha tracejada = BKS 0,0%)</text>',
    ]

    for idx, pname in enumerate(panels):
        px = ml + idx * (pw + gap)
        elems.append(f'<rect x="{px}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        for tk in [-1, 0, 1, 2, 3, 4, 5]:
            yy = y_px(tk)
            col = "#ef4444" if tk == 0 else "#e2e8f0"
            dash = ' stroke-dasharray="4,3"' if tk == 0 else ""
            elems.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
            if idx == 0:
                elems.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tk:+.0f}%</text>')
        for tt in [0, 3, 6, 9, 12, 15]:
            xx = px + (tt / 15.0) * pw
            elems.append(f'<text x="{xx:.1f}" y="{mt+ph+15}" text-anchor="middle" font-size="10" fill="#475569">{tt}s</text>')
        elems.append(f'<text x="{px+pw/2:.1f}" y="{mt-10}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">{pname}</text>')

        curves = seeds_sum[pname]["anytime_curves"]
        for alg, col in [("GRASP", "#64748b"), ("A-ILS-PR", "#2563eb")]:
            pts = [(px + (pt["time"] / 15.0) * pw, y_px(pt["mean_gap_pct"])) for pt in curves[alg] if pt["mean_gap_pct"] is not None]
            if pts:
                pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{pstr}"/>')
                for x, y in pts:
                    elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}"/>')

    elems.append(f'<text x="{w/2:.1f}" y="{mt+ph+38}" text-anchor="middle" font-size="12" fill="#334155">Tempo (segundos)</text>')
    elems.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90, 18, {mt+ph/2:.1f})">Gap Médio (%)</text>')
    elems.append(f'<line x1="{ml}" y1="{h-20}" x2="{ml+24}" y2="{h-20}" stroke="#64748b" stroke-width="2.5"/><text x="{ml+30}" y="{h-16}" font-size="12" fill="#1e293b">GRASP (Etapa 2)</text>')
    elems.append(f'<line x1="{ml+200}" y1="{h-20}" x2="{ml+224}" y2="{h-20}" stroke="#2563eb" stroke-width="2.5"/><text x="{ml+230}" y="{h-16}" font-size="12" fill="#1e293b">A-ILS-PR (Etapa 3)</text>')
    elems.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(elems))


def export_analysis_and_plots(full_records: list[dict], seeds_records: list[dict] | None = None) -> dict:
    os.makedirs(GRAF_DIR, exist_ok=True)
    analysis = analyze_results(full_records, seeds_records)
    with open(ANALISE_JSON, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    rows_c1 = [r for r in analysis["paired_instances"] if r["dataset"] == "C1"]
    rows_c2 = [r for r in analysis["paired_instances"] if r["dataset"] == "C2"]
    if rows_c1:
        _render_gap_bar_svg(rows_c1, "Comparação Pareada em C1 (21 Instâncias Reais MESS 2024)", "Orçamento igual de 15 s por instância (menor gap é melhor)", os.path.join(GRAF_DIR, "comparacao_c1.svg"))
    if rows_c2:
        _render_gap_bar_svg(rows_c2, "Comparação Pareada em C2 (34 Instâncias Esparsas MESS 2024)", "Orçamento igual de 15 s por instância (menor gap é melhor)", os.path.join(GRAF_DIR, "comparacao_c2.svg"))
    _render_summary_sets_svg(analysis, os.path.join(GRAF_DIR, "resumo_conjuntos.svg"))
    _render_convergence_svg(analysis, os.path.join(GRAF_DIR, "convergencia_anytime.svg"))

    print("\n=== RESUMO ESTATÍSTICO ETAPA 3 (GRASP vs. A-ILS-PR) ===")
    for lbl, ds in analysis["datasets_summary"].items():
        wc = ds["wilcoxon_cost"]
        print(
            f"  [{lbl:3s}] N={wc['n']:2d} | GRASP Gap Méd={ds['grasp_gap_stats']['mean']:+.3f}% (Med={ds['grasp_gap_stats']['median']:+.3f}%) | "
            f"A-ILS-PR Gap Méd={ds['ails_gap_stats']['mean']:+.3f}% (Med={ds['ails_gap_stats']['median']:+.3f}%) | "
            f"Vitórias A-ILS-PR/Emp/GRASP = {wc['wins_ails']}/{wc['ties']}/{wc['wins_grasp']} | "
            f"W={wc['W']}, p={wc['p_value']:.3e}"
        )
    return analysis


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Experimentos Comparativos da Etapa 3 (TA-TSP).")
    parser.add_argument("--suite", required=True, choices=["full", "seeds", "analyze"], help="Bateria a executar")
    parser.add_argument("--time-limit", type=float, default=15.0, help="Limite de tempo (s) por execução")
    parser.add_argument("--seed", type=int, default=42, help="Semente para a suíte full")
    parser.add_argument("--resume", action="store_true", help="Retoma execuções já salvas")
    args = parser.parse_args()

    if args.suite == "full":
        full_recs = run_full_suite(time_limit=args.time_limit, seed=args.seed, resume=args.resume)
        seeds_recs = json.load(open(SEEDS_JSON)) if os.path.exists(SEEDS_JSON) else None
        export_analysis_and_plots(full_recs, seeds_recs)
    elif args.suite == "seeds":
        seeds_recs = run_seeds_suite(time_limit=args.time_limit, resume=args.resume)
        full_recs = json.load(open(FULL_JSON)) if os.path.exists(FULL_JSON) else []
        if full_recs:
            export_analysis_and_plots(full_recs, seeds_recs)
    elif args.suite == "analyze":
        full_recs = json.load(open(FULL_JSON))
        seeds_recs = json.load(open(SEEDS_JSON)) if os.path.exists(SEEDS_JSON) else None
        export_analysis_and_plots(full_recs, seeds_recs)


if __name__ == "__main__":
    main()

