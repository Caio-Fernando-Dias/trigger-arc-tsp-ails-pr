# Meta-heurística A-ILS-PR para o Trigger Arc TSP (Etapa 3)

![C++20](https://img.shields.io/badge/C%2B%2B20-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white) ![Google OR-Tools](https://img.shields.io/badge/Google%20OR--Tools-4285F4?style=for-the-badge&logo=google&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white) ![Linux](https://img.shields.io/badge/Linux-FCC624?style=for-the-badge&logo=linux&logoColor=black) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

Este diretório contém a implementação da heurística própria **A-ILS-PR** (*Adaptive Iterated Local Search with Path Relinking, Prefix-Cached VND and Elite Trigger-Memory MIP*) desenvolvida na Etapa 3 para o **Trigger Arc Traveling Salesman Problem (TATSP)**, bem como a implementação de referência da Etapa 2 (**GRASP** de Salvà Soler & de Lambertye, 2025) e os scripts de experimentação estatística pareada.

## Tecnologias Utilizadas

- **Núcleo Computacional**: **C++20** (compilado com `g++ -std=c++20 -O3 -march=native` via **GNU Make** para biblioteca compartilhada `src/libta_tsp_core.so`)
- **Ponte Nativa & Orquestração**: **Python 3.12+** com **`ctypes`** para invocação direta de buffers em memória sem cópia extra
- **Otimização Exata & Subproblemas**: **Google OR-Tools** (`>= 9.10.0`) — **CP-SAT** (geração de pool de rotas ATSP na construção e *baseline* exato) e **SCIP** (formulação MIP)
- **Computação Numérica & Estatística**: **NumPy** (`>= 2.0.0`) e **SciPy** (`>= 1.14.0`, testes pareados não-paramétricos de Wilcoxon *signed-rank*)
- **Visualização & Portabilidade**: gráficos vetoriais **SVG** gerados nativamente e **Docker** (`python:3.12-slim`) para execução reprodutível

## Estrutura do Projeto

- `src/ta_tsp_core.cpp`: Núcleo computacional em **C++20** compilado para biblioteca compartilhada (`ta_tsp_core.so`), incluindo:
  - Avaliador exato de rotas com *triggers*, pré-computação de custos por prefixo (`compute_prefix_costs`, `evaluate_from_prefix`) e filtro de arcos relevantes de entrada (`has_incoming_rel`);
  - Busca local VND da Etapa 2 (`grasp_local_search`) e busca local VND com cache de prefixo da Etapa 3 (`ails_vnd_local_search`: `Relocate -> OrOpt(2) -> SwapTwo -> TwoOpt`);
  - Perturbação viável guiada por *triggers* (`ails_perturb_ruin_reinsert`), *Path Relinking* viável (`ails_path_relink`) e construção de matriz de custo com memória de elite para reinicialização via MIP (`compute_elite_mip_bias_costs`).
- `src/ails_pr_tatsp.py`: Orquestração da heurística **A-ILS-PR** (inicialização multi-semente via CP-SAT/OR-Tools, pool de soluções de elite com critério de diversidade posicional, perturbação adaptativa, VND, *Path Relinking* e reinício com memória de *triggers*).
- `src/grasp_tatsp.py`: Implementação fiel do **GRASP** da literatura (Etapa 2) mantida para execução e comparação pareada justa no mesmo hardware e limite de tempo.
- `src/solver_mip.py`: Formulação exata via MIP (OR-Tools SCIP) e construtor de soluções via CP-SAT.
- `src/main.py`: Interface de linha de comando (`--method ails_pr|grasp|greedy|randomized|k_greedy|exact_mip`).
- `src/etapa3_experimentos.py`: Pipeline experimental completo (comparação pareada nas 67 instâncias `C1`, `C2` e `RG`, análise de variância com 5 sementes em instâncias grandes, testes de Wilcoxon e geração dos gráficos SVG).
- `instancias/`: Conjuntos `C1` (21 instâncias), `C2` (34 instâncias) e `RG` (180 instâncias, com subconjunto comparativo de 12 instâncias com *baseline* MIP), além de `competition_solutions.csv` e `rg_mip_baseline.csv`.
- `resultados/` e `graficos/`: Resultados consolidados (`etapa3_full.csv`, `etapa3_seeds.csv`, `etapa3_analise.json`) e gráficos vetoriais gerados.

## Pré-requisitos e Compilação

- Compilador **g++** com suporte a **C++20** e `make`
- **Python 3.12+** com `numpy`, `ortools` e `scipy`

```bash
# Compilar o núcleo C++20
make clean && make

# (Opcional) Configurar ambiente Python local, se não estiver usando o .venv existente
python3 -m venv .venv
.venv/bin/pip install "numpy>=2.0.0" "ortools>=9.10.0" "scipy>=1.14.0"
```

## Execução

### Resolver uma instância individual

```bash
# Heurística desenvolvida (A-ILS-PR - padrão)
.venv/bin/python src/main.py --instance C1/grf3.txt --method ails_pr --time-limit 15.0 --seed 42

# Heurística da literatura (GRASP)
.venv/bin/python src/main.py --instance C1/grf3.txt --method grasp --time-limit 15.0 --seed 42
```

### Reproduzir os experimentos estatísticos da Etapa 3

```bash
# Bateria completa pareada (67 instâncias: C1 + C2 + RG, 15s por algoritmo)
.venv/bin/python src/etapa3_experimentos.py --suite full --time-limit 15.0 --resume

# Análise multi-semente (5 sementes em 6 instâncias grandes)
.venv/bin/python src/etapa3_experimentos.py --suite seeds --time-limit 15.0 --resume

# Reprocessar análise estatística (Wilcoxon) e gráficos SVG a partir dos JSONs salvos
.venv/bin/python src/etapa3_experimentos.py --suite analyze
```

### Execução via Docker

```bash
docker build -t tatsp-etapa3 .
docker run --rm tatsp-etapa3 python src/main.py --instance C1/grf3.txt --method ails_pr --time-limit 15.0 --seed 42
```

## Resumo dos Resultados (15s por instância, semente 42)

- **Global (`N = 67`)**: **A-ILS-PR** obteve gap mediano de `+0,000%` (média `-0,193%`, IQR `0,3135`) contra `+0,463%` do **GRASP** (média `+1,083%`, IQR `0,8823`), com **48 vitórias**, **14 empates** e **5 derrotas** (Teste de Wilcoxon pareado: `W = 90,0`, `p = 3,070e-08`), igualando ou superando o BKS em `55/67` instâncias (`33/67` estritamente menores que o BKS de referência).

