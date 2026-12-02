// Caio Fernando Dias - 2020.1.08.046
// Trabalho Final - Etapa 2 (DCE770 - Heurísticas e Metaheurísticas)
// Implementação do núcleo de alto desempenho para o Trigger Arc TSP (TA-TSP)
// Referência: Salvà Soler, J.; de Lambertye, G. (2025) - arXiv:2508.08477v3

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

struct Relation {
    int trigger_arc;
    int target_arc;
    int a1;
    int a2;
    int b1;
    int b2;
    double cost;
};

struct TATSPInstance {
    int n = 0;
    int m = 0;
    int r = 0;

    std::vector<int> arc_u;
    std::vector<int> arc_v;
    std::vector<double> base_cost;

    // Matriz densa n x n mapeando (u, v) -> índice interno do arco [0..m-1], ou -1 se inexistente
    std::vector<int> adj_arc;

    // Lista de vizinhos de saída por nó u: pares (v, arc_idx)
    std::vector<std::vector<std::pair<int, int>>> out_neighbors;

    // Matriz densa m x m mapeando (trigger_arc, target_arc) -> custo da relação ativa, ou -1.0 se inexistente
    std::vector<double> rel_matrix;

    // Lista sequencial de relações para cálculo rápido na construção MIP Bias
    std::vector<Relation> relations;

    // Marca se um arco aparece como alvo de ao menos uma relação (otimiza avaliação exata)
    std::vector<uint8_t> has_incoming_rel;
};

// Leitor léxico rápido baseado em buffer para arquivos grandes (ex.: C1 com >4.5 milhões de relações)
class FastScanner {
    FILE* fp_;
    static constexpr size_t BUF_SIZE = 1 << 20; // 1 MB
    char* buf_;
    size_t pos_ = 0;
    size_t len_ = 0;

    inline char next_char() {
        if (pos_ >= len_) {
            len_ = std::fread(buf_, 1, BUF_SIZE, fp_);
            pos_ = 0;
            if (len_ == 0) return EOF;
        }
        return buf_[pos_++];
    }

public:
    explicit FastScanner(FILE* fp) : fp_(fp) {
        buf_ = new char[BUF_SIZE];
    }
    ~FastScanner() {
        delete[] buf_;
    }

    bool next_int(int& out) {
        char c = next_char();
        while (c != EOF && (c <= ' ')) c = next_char();
        if (c == EOF) return false;
        int sign = 1;
        if (c == '-') {
            sign = -1;
            c = next_char();
        }
        int val = 0;
        while (c >= '0' && c <= '9') {
            val = val * 10 + (c - '0');
            c = next_char();
        }
        out = val * sign;
        return true;
    }

    bool next_double(double& out) {
        char c = next_char();
        while (c != EOF && (c <= ' ')) c = next_char();
        if (c == EOF) return false;
        double sign = 1.0;
        if (c == '-') {
            sign = -1.0;
            c = next_char();
        }
        double val = 0.0;
        while (c >= '0' && c <= '9') {
            val = val * 10.0 + (c - '0');
            c = next_char();
        }
        if (c == '.') {
            double place = 0.1;
            c = next_char();
            while (c >= '0' && c <= '9') {
                val += (c - '0') * place;
                place *= 0.1;
                c = next_char();
            }
        }
        if (c == 'e' || c == 'E') {
            int exp_sign = 1;
            c = next_char();
            if (c == '-') { exp_sign = -1; c = next_char(); }
            else if (c == '+') { c = next_char(); }
            int exp_val = 0;
            while (c >= '0' && c <= '9') {
                exp_val = exp_val * 10 + (c - '0');
                c = next_char();
            }
            val *= std::pow(10.0, exp_sign * exp_val);
        }
        out = val * sign;
        return true;
    }
};

// Avalia o custo exato de uma sequência de n arcos (ciclo hamiltoniano iniciando no depósito 0)
// Regra "last trigger" (Seção 3.1, Eq. 1-2): para cada arco e_q, o último gatilho e_p (p < q) prevalece.
static inline double evaluate_tour_arcs(const TATSPInstance* inst, const int* tour_arcs) {
    const int n = inst->n;
    const int m = inst->m;
    const double* base = inst->base_cost.data();
    const double* rel = inst->rel_matrix.data();
    const uint8_t* has_in = inst->has_incoming_rel.data();

    double total = 0.0;
    for (int q = 0; q < n; ++q) {
        const int eq = tour_arcs[q];
        double cost_q = base[eq];
        if (has_in[eq]) {
            for (int p = q - 1; p >= 0; --p) {
                const double rc = rel[static_cast<size_t>(tour_arcs[p]) * m + eq];
                if (rc >= 0.0) {
                    cost_q = rc;
                    break;
                }
            }
        }
        total += cost_q;
    }
    return total;
}

static inline void compute_prefix_costs(
    const TATSPInstance* inst,
    const int* tour_arcs,
    int len,
    double* prefix_sum,
    int start_q = 0
) {
    const int m = inst->m;
    const double* base = inst->base_cost.data();
    const double* rel = inst->rel_matrix.data();
    const uint8_t* has_in = inst->has_incoming_rel.data();

    if (start_q <= 0) {
        prefix_sum[0] = 0.0;
        start_q = 0;
    }
    for (int q = start_q; q < len; ++q) {
        const int eq = tour_arcs[q];
        double cost_q = base[eq];
        if (has_in[eq]) {
            for (int p = q - 1; p >= 0; --p) {
                const double rc = rel[static_cast<size_t>(tour_arcs[p]) * m + eq];
                if (rc >= 0.0) {
                    cost_q = rc;
                    break;
                }
            }
        }
        prefix_sum[q + 1] = prefix_sum[q] + cost_q;
    }
}

static inline double evaluate_from_prefix(
    const TATSPInstance* inst,
    const int* tour_arcs,
    int len,
    const double* prefix_sum,
    int start_q
) {
    const int m = inst->m;
    const double* base = inst->base_cost.data();
    const double* rel = inst->rel_matrix.data();
    const uint8_t* has_in = inst->has_incoming_rel.data();

    if (start_q < 0) start_q = 0;
    double total = prefix_sum[start_q];
    for (int q = start_q; q < len; ++q) {
        const int eq = tour_arcs[q];
        double cost_q = base[eq];
        if (has_in[eq]) {
            for (int p = q - 1; p >= 0; --p) {
                const double rc = rel[static_cast<size_t>(tour_arcs[p]) * m + eq];
                if (rc >= 0.0) {
                    cost_q = rc;
                    break;
                }
            }
        }
        total += cost_q;
    }
    return total;
}

static inline bool tour_nodes_to_arcs(const TATSPInstance* inst, const int* tour_nodes, int* out_arcs) {
    const int n = inst->n;
    if (tour_nodes[0] != 0) return false;
    const int* adj = inst->adj_arc.data();
    for (int k = 0; k < n - 1; ++k) {
        int a = adj[tour_nodes[k] * n + tour_nodes[k + 1]];
        if (a < 0) return false;
        out_arcs[k] = a;
    }
    int last_a = adj[tour_nodes[n - 1] * n + 0];
    if (last_a < 0) return false;
    out_arcs[n - 1] = last_a;
    return true;
}

extern "C" {

TATSPInstance* load_instance(const char* filepath) {
    FILE* fp = std::fopen(filepath, "rb");
    if (!fp) return nullptr;

    FastScanner scanner(fp);
    auto* inst = new TATSPInstance();
    if (!scanner.next_int(inst->n) || !scanner.next_int(inst->m) || !scanner.next_int(inst->r)) {
        std::fclose(fp);
        delete inst;
        return nullptr;
    }

    const int n = inst->n;
    const int m = inst->m;
    const int r = inst->r;

    inst->arc_u.resize(m);
    inst->arc_v.resize(m);
    inst->base_cost.resize(m);
    inst->adj_arc.assign(static_cast<size_t>(n) * n, -1);
    inst->out_neighbors.resize(n);

    std::unordered_map<int, int> ext_arc_to_dense;
    ext_arc_to_dense.reserve(static_cast<size_t>(m) * 2);

    for (int idx = 0; idx < m; ++idx) {
        int ext_id = 0, u = 0, v = 0;
        double c = 0.0;
        scanner.next_int(ext_id);
        scanner.next_int(u);
        scanner.next_int(v);
        scanner.next_double(c);

        inst->arc_u[idx] = u;
        inst->arc_v[idx] = v;
        inst->base_cost[idx] = c;
        inst->adj_arc[u * n + v] = idx;
        inst->out_neighbors[u].emplace_back(v, idx);
        ext_arc_to_dense[ext_id] = idx;
    }

    inst->rel_matrix.assign(static_cast<size_t>(m) * m, -1.0);
    inst->has_incoming_rel.assign(m, 0);
    inst->relations.reserve(r);

    for (int idx = 0; idx < r; ++idx) {
        int rel_id = 0, ext_ta = 0, a1 = 0, a2 = 0, ext_tb = 0, b1 = 0, b2 = 0;
        double rc = 0.0;
        if (!scanner.next_int(rel_id)) break;
        scanner.next_int(ext_ta);
        scanner.next_int(a1);
        scanner.next_int(a2);
        scanner.next_int(ext_tb);
        scanner.next_int(b1);
        scanner.next_int(b2);
        scanner.next_double(rc);

        int ta = -1;
        auto it_a = ext_arc_to_dense.find(ext_ta);
        if (it_a != ext_arc_to_dense.end()) ta = it_a->second;
        else if (a1 >= 0 && a1 < n && a2 >= 0 && a2 < n) ta = inst->adj_arc[a1 * n + a2];

        int tb = -1;
        auto it_b = ext_arc_to_dense.find(ext_tb);
        if (it_b != ext_arc_to_dense.end()) tb = it_b->second;
        else if (b1 >= 0 && b1 < n && b2 >= 0 && b2 < n) tb = inst->adj_arc[b1 * n + b2];

        if (ta >= 0 && tb >= 0) {
            inst->rel_matrix[static_cast<size_t>(ta) * m + tb] = rc;
            inst->has_incoming_rel[tb] = 1;
            inst->relations.push_back(Relation{ta, tb, a1, a2, b1, b2, rc});
        }
    }

    std::fclose(fp);
    return inst;
}

void free_instance(TATSPInstance* inst) {
    delete inst;
}

int get_num_nodes(const TATSPInstance* inst) { return inst ? inst->n : 0; }
int get_num_arcs(const TATSPInstance* inst) { return inst ? inst->m : 0; }
int get_num_relations(const TATSPInstance* inst) { return inst ? static_cast<int>(inst->relations.size()) : 0; }

void get_arcs_data(const TATSPInstance* inst, int* out_u, int* out_v, double* out_base_cost) {
    const int m = inst->m;
    std::memcpy(out_u, inst->arc_u.data(), sizeof(int) * m);
    std::memcpy(out_v, inst->arc_v.data(), sizeof(int) * m);
    std::memcpy(out_base_cost, inst->base_cost.data(), sizeof(double) * m);
}

double evaluate_tour(const TATSPInstance* inst, const int* tour_nodes) {
    const int n = inst->n;
    std::vector<int> tour_arcs(n);
    std::vector<uint8_t> seen(n, 0);
    for (int i = 0; i < n; ++i) {
        int u = tour_nodes[i];
        if (u < 0 || u >= n || seen[u]) return std::numeric_limits<double>::infinity();
        seen[u] = 1;
    }
    if (!tour_nodes_to_arcs(inst, tour_nodes, tour_arcs.data())) {
        return std::numeric_limits<double>::infinity();
    }
    return evaluate_tour_arcs(inst, tour_arcs.data());
}

// Heurística Construtiva 1: Simple Randomized Construction (SRC) - Seção 3.3
// Constrói iterativamente a partir do depósito 0 escolhendo vizinhos factíveis uniformemente ao acaso.
int construct_src(const TATSPInstance* inst, uint64_t seed, int* out_tour, double* out_cost) {
    const int n = inst->n;
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> visited(n, 0);
    std::vector<int> tour_arcs(n);

    out_tour[0] = 0;
    visited[0] = 1;

    std::vector<std::pair<int, int>> candidates;
    candidates.reserve(n);

    for (int step = 1; step < n; ++step) {
        int u = out_tour[step - 1];
        candidates.clear();
        for (const auto& [v, a_idx] : inst->out_neighbors[u]) {
            if (!visited[v]) {
                // No último passo, exige-se arco de retorno ao depósito 0 (Seção 3.3)
                if (step == n - 1 && inst->adj_arc[v * n + 0] < 0) continue;
                candidates.emplace_back(v, a_idx);
            }
        }
        if (candidates.empty()) {
            *out_cost = std::numeric_limits<double>::infinity();
            return 0; // Falha em encontrar ciclo hamiltoniano viável
        }
        std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
        auto [chosen_v, chosen_arc] = candidates[dist(rng)];
        out_tour[step] = chosen_v;
        tour_arcs[step - 1] = chosen_arc;
        visited[chosen_v] = 1;
    }

    int closing_arc = inst->adj_arc[out_tour[n - 1] * n + 0];
    if (closing_arc < 0) {
        *out_cost = std::numeric_limits<double>::infinity();
        return 0;
    }
    tour_arcs[n - 1] = closing_arc;
    *out_cost = evaluate_tour_arcs(inst, tour_arcs.data());
    return 1;
}

// Heurística Construtiva 2: Randomized Greedy Construction (RGC) - Seções 3.3 e 3.5
// Usa avaliação incremental exata (Delta Evaluation) e Lista Restrita de Candidatos (RCL) controlada por alpha.
int construct_rgc(const TATSPInstance* inst, double alpha, uint64_t seed, int* out_tour, double* out_cost) {
    const int n = inst->n;
    const int m = inst->m;
    const double* base = inst->base_cost.data();
    const double* rel = inst->rel_matrix.data();

    std::mt19937_64 rng(seed);
    std::vector<uint8_t> visited(n, 0);
    std::vector<int> partial_arcs(n);

    out_tour[0] = 0;
    visited[0] = 1;

    struct Cand {
        double inc_cost;
        int v;
        int arc_idx;
    };
    std::vector<Cand> candidates;
    candidates.reserve(n);

    for (int step = 1; step < n; ++step) {
        int u = out_tour[step - 1];
        candidates.clear();

        for (const auto& [v, a_idx] : inst->out_neighbors[u]) {
            if (visited[v]) continue;
            if (step == n - 1 && inst->adj_arc[v * n + 0] < 0) continue;

            // Delta evaluation para o arco candidato a_idx dado o prefixo partial_arcs[0..step-2]
            double inc = base[a_idx];
            for (int p = step - 2; p >= 0; --p) {
                double rc = rel[static_cast<size_t>(partial_arcs[p]) * m + a_idx];
                if (rc >= 0.0) {
                    inc = rc;
                    break;
                }
            }

            // No último passo (fechamento ao depósito 0), contabiliza também o arco de retorno (v, 0)
            if (step == n - 1) {
                int close_arc = inst->adj_arc[v * n + 0];
                double close_inc = base[close_arc];
                double rc_last = rel[static_cast<size_t>(a_idx) * m + close_arc];
                if (rc_last >= 0.0) {
                    close_inc = rc_last;
                } else {
                    for (int p = step - 2; p >= 0; --p) {
                        double rc = rel[static_cast<size_t>(partial_arcs[p]) * m + close_arc];
                        if (rc >= 0.0) {
                            close_inc = rc;
                            break;
                        }
                    }
                }
                inc += close_inc;
            }

            candidates.push_back(Cand{inc, v, a_idx});
        }

        if (candidates.empty()) {
            *out_cost = std::numeric_limits<double>::infinity();
            return 0;
        }

        std::sort(candidates.begin(), candidates.end(), [](const Cand& a, const Cand& b) {
            return a.inc_cost < b.inc_cost;
        });

        // Tamanho da RCL proporcional à fração alpha de vizinhos viáveis (Seção 3.3 e 4.5)
        double clamped_alpha = std::max(0.0, std::min(1.0, alpha));
        size_t rcl_size = 1 + static_cast<size_t>(std::floor(clamped_alpha * static_cast<double>(candidates.size() - 1) + 1e-9));
        if (rcl_size > candidates.size()) rcl_size = candidates.size();

        std::uniform_int_distribution<size_t> dist(0, rcl_size - 1);
        const Cand& chosen = candidates[dist(rng)];

        out_tour[step] = chosen.v;
        partial_arcs[step - 1] = chosen.arc_idx;
        visited[chosen.v] = 1;
    }

    int close_arc = inst->adj_arc[out_tour[n - 1] * n + 0];
    if (close_arc < 0) {
        *out_cost = std::numeric_limits<double>::infinity();
        return 0;
    }
    partial_arcs[n - 1] = close_arc;
    *out_cost = evaluate_tour_arcs(inst, partial_arcs.data());
    return 1;
}

// Calcula os custos estáticos modificados c'(k) da heurística MIP-based Biased Perturbation (Seção 3.3)
void compute_mip_bias_costs(
    const TATSPInstance* inst,
    double alpha,
    double beta,
    uint64_t seed,
    double* out_modified_costs
) {
    const int n = inst->n;
    const int m = inst->m;

    std::memcpy(out_modified_costs, inst->base_cost.data(), sizeof(double) * m);

    // 1. Gera permutação aleatória P dos nós e registra pos[i]
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int> pos(n);
    for (int idx = 0; idx < n; ++idx) {
        pos[perm[idx]] = idx;
    }

    // 2. Pré-calcula distâncias cíclicas d_ij, p_ij = 1 / d_ij e potências 1 / d^beta
    std::vector<int> cyc_dist(static_cast<size_t>(n) * n, 1);
    std::vector<double> p_node(static_cast<size_t>(n) * n, 1.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                cyc_dist[i * n + j] = 1;
                p_node[i * n + j] = 1.0;
            } else {
                int diff = std::abs(pos[i] - pos[j]);
                int d = std::min(diff, n - diff);
                cyc_dist[i * n + j] = d;
                p_node[i * n + j] = 1.0 / static_cast<double>(d);
            }
        }
    }

    std::vector<double> inv_d_beta(n + 1, 1.0);
    for (int d = 1; d <= n; ++d) {
        inv_d_beta[d] = 1.0 / std::pow(static_cast<double>(d), beta);
    }

    // 3. Acumula penalidades nos arcos gatilho e alvo: c'(k) += alpha * p_r * c_r
    for (const Relation& rel : inst->relations) {
        const double p_a = p_node[rel.a1 * n + rel.a2];
        const double p_b = p_node[rel.b1 * n + rel.b2];
        const int d_a2_b1 = cyc_dist[rel.a2 * n + rel.b1];
        const double p_r = p_a * p_b * inv_d_beta[d_a2_b1];
        const double penalty = alpha * p_r * rel.cost;

        out_modified_costs[rel.trigger_arc] += penalty;
        out_modified_costs[rel.target_arc] += penalty;
    }
}

// Busca Local Multi-Vizinhança com estratégia First-Improvement (Algoritmo 2 - Seção 3.4)
// Códigos dos operadores em neighborhood_order:
//   1 = TwoOpt
//   2 = SwapTwo
//   3 = Relocate
double multi_neighborhood_local_search(
    const TATSPInstance* inst,
    int* tour,
    const int* neighborhood_order,
    int num_neighborhoods,
    double max_time_seconds
) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    const int n = inst->n;
    const int* adj = inst->adj_arc.data();

    std::vector<int> cur_arcs(n);
    if (!tour_nodes_to_arcs(inst, tour, cur_arcs.data())) {
        return std::numeric_limits<double>::infinity();
    }
    double best_cost = evaluate_tour_arcs(inst, cur_arcs.data());
    if (num_neighborhoods <= 0 || n <= 3) return best_cost;

    std::vector<int> cand_tour(n);
    std::vector<int> cand_arcs(n);

    bool improved = true;
    int check_counter = 0;

    while (improved) {
        improved = false;

        for (int nh_idx = 0; nh_idx < num_neighborhoods; ++nh_idx) {
            const int op = neighborhood_order[nh_idx];

            if (op == 1) {
                // Vizinhança 2-Opt: reverte o segmento tour[i..j], mantendo depósito tour[0] = 0 fixo
                for (int i = 1; i < n - 1 && !improved; ++i) {
                    // Verifica primeiro o arco (tour[i-1], tour[j]) dentro do laço de j
                    const int prev_node = tour[i - 1];
                    for (int j = i + 1; j < n; ++j) {
                        if ((++check_counter & 1023) == 0) {
                            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                            if (elapsed >= max_time_seconds) return best_cost;
                        }

                        const int next_node = (j + 1 < n) ? tour[j + 1] : 0;
                        int a_enter = adj[prev_node * n + tour[j]];
                        if (a_enter < 0) continue;
                        int a_exit = adj[tour[i] * n + next_node];
                        if (a_exit < 0) continue;

                        // Verifica viabilidade dos arcos internos revertidos
                        bool feasible = true;
                        for (int k = j; k > i; --k) {
                            if (adj[tour[k] * n + tour[k - 1]] < 0) {
                                feasible = false;
                                break;
                            }
                        }
                        if (!feasible) continue;

                        // Monta sequência de arcos candidata diretamente
                        for (int k = 0; k < i - 1; ++k) cand_arcs[k] = cur_arcs[k];
                        cand_arcs[i - 1] = a_enter;
                        int pos_arc = i;
                        for (int k = j; k > i; --k) {
                            cand_arcs[pos_arc++] = adj[tour[k] * n + tour[k - 1]];
                        }
                        cand_arcs[j] = a_exit;
                        for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                        double c = evaluate_tour_arcs(inst, cand_arcs.data());
                        if (c < best_cost - 1e-7) {
                            std::reverse(tour + i, tour + j + 1);
                            cur_arcs.swap(cand_arcs);
                            best_cost = c;
                            improved = true;
                            break;
                        }
                    }
                }
            } else if (op == 2) {
                // Vizinhança SwapTwo: troca as posições de dois nós não-depósito tour[i] e tour[j]
                for (int i = 1; i < n - 1 && !improved; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        if ((++check_counter & 1023) == 0) {
                            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                            if (elapsed >= max_time_seconds) return best_cost;
                        }

                        const int u_i = tour[i];
                        const int u_j = tour[j];
                        const int prev_i = tour[i - 1];
                        const int next_j = (j + 1 < n) ? tour[j + 1] : 0;

                        if (j == i + 1) {
                            int a1 = adj[prev_i * n + u_j];
                            if (a1 < 0) continue;
                            int a2 = adj[u_j * n + u_i];
                            if (a2 < 0) continue;
                            int a3 = adj[u_i * n + next_j];
                            if (a3 < 0) continue;

                            cand_arcs = cur_arcs;
                            cand_arcs[i - 1] = a1;
                            cand_arcs[i] = a2;
                            cand_arcs[j] = a3;
                        } else {
                            const int next_i = tour[i + 1];
                            const int prev_j = tour[j - 1];

                            int a1 = adj[prev_i * n + u_j];
                            if (a1 < 0) continue;
                            int a2 = adj[u_j * n + next_i];
                            if (a2 < 0) continue;
                            int a3 = adj[prev_j * n + u_i];
                            if (a3 < 0) continue;
                            int a4 = adj[u_i * n + next_j];
                            if (a4 < 0) continue;

                            cand_arcs = cur_arcs;
                            cand_arcs[i - 1] = a1;
                            cand_arcs[i] = a2;
                            cand_arcs[j - 1] = a3;
                            cand_arcs[j] = a4;
                        }

                        double c = evaluate_tour_arcs(inst, cand_arcs.data());
                        if (c < best_cost - 1e-7) {
                            std::swap(tour[i], tour[j]);
                            cur_arcs.swap(cand_arcs);
                            best_cost = c;
                            improved = true;
                            break;
                        }
                    }
                }
            } else if (op == 3) {
                // Vizinhança Relocate: remove o nó tour[i] e o reinsere na posição j != i
                for (int i = 1; i < n && !improved; ++i) {
                    const int v_mov = tour[i];
                    const int prev_i = tour[i - 1];
                    const int next_i = (i + 1 < n) ? tour[i + 1] : 0;
                    const int a_bypass = adj[prev_i * n + next_i];
                    if (a_bypass < 0) continue; // Sem arco para fechar a remoção de tour[i]

                    for (int j = 1; j < n; ++j) {
                        if (j == i) continue;
                        if ((++check_counter & 1023) == 0) {
                            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                            if (elapsed >= max_time_seconds) return best_cost;
                        }

                        if (j < i) {
                            // Insere v_mov antes do atual tour[j] (entre tour[j-1] e tour[j])
                            const int left = tour[j - 1];
                            const int right = tour[j];
                            int a_in = adj[left * n + v_mov];
                            if (a_in < 0) continue;
                            int a_out = adj[v_mov * n + right];
                            if (a_out < 0) continue;

                            for (int k = 0; k < j - 1; ++k) cand_arcs[k] = cur_arcs[k];
                            cand_arcs[j - 1] = a_in;
                            cand_arcs[j] = a_out;
                            for (int k = j; k < i - 1; ++k) cand_arcs[k + 1] = cur_arcs[k];
                            cand_arcs[i] = a_bypass;
                            for (int k = i + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                            double c = evaluate_tour_arcs(inst, cand_arcs.data());
                            if (c < best_cost - 1e-7) {
                                for (int k = i; k > j; --k) tour[k] = tour[k - 1];
                                tour[j] = v_mov;
                                cur_arcs.swap(cand_arcs);
                                best_cost = c;
                                improved = true;
                                break;
                            }
                        } else {
                            // j > i: após remover tour[i], v_mov entra na posição j (após o atual tour[j])
                            const int left = tour[j];
                            const int right = (j + 1 < n) ? tour[j + 1] : 0;
                            int a_in = adj[left * n + v_mov];
                            if (a_in < 0) continue;
                            int a_out = adj[v_mov * n + right];
                            if (a_out < 0) continue;

                            for (int k = 0; k < i - 1; ++k) cand_arcs[k] = cur_arcs[k];
                            cand_arcs[i - 1] = a_bypass;
                            for (int k = i + 1; k < j; ++k) cand_arcs[k - 1] = cur_arcs[k];
                            cand_arcs[j - 1] = a_in;
                            cand_arcs[j] = a_out;
                            for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                            double c = evaluate_tour_arcs(inst, cand_arcs.data());
                            if (c < best_cost - 1e-7) {
                                for (int k = i; k < j; ++k) tour[k] = tour[k + 1];
                                tour[j] = v_mov;
                                cur_arcs.swap(cand_arcs);
                                best_cost = c;
                                improved = true;
                                break;
                            }
                        }
                    }
                }
            }

            if (improved) {
                break; // First-improvement: reinicia a partir da primeira vizinhança (Algoritmo 2, linha 16)
            }
        }
    }

    return best_cost;
}

// ============================================================================
// ETAPA 3: Núcleo C++20 da Meta-heurística Própria A-ILS-PR
//   1. VND 4-Vizinhanças com Cache de Prefixos: Relocate -> OrOpt(2) -> SwapTwo -> TwoOpt
//   2. Perturbação Trigger-Aware Ruin & Greedy Reinsert + Feasible Multi-Kick
//   3. Path Relinking Direcionado entre Solução Corrente e Guia Elite
//   4. Perturbação MIP Guiada por Memória Adaptativa de Gatilhos e Frequência Elite
// ============================================================================

double ails_vnd_local_search(
    const TATSPInstance* inst,
    int* tour,
    double max_time_seconds
) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    const int n = inst->n;
    const int* adj = inst->adj_arc.data();

    std::vector<int> cur_arcs(n);
    if (!tour_nodes_to_arcs(inst, tour, cur_arcs.data())) {
        return std::numeric_limits<double>::infinity();
    }
    std::vector<double> prefix_sum(n + 1, 0.0);
    compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), 0);
    double best_cost = prefix_sum[n];
    if (n <= 3) return best_cost;

    std::vector<int> cand_arcs(n);
    bool improved = true;
    int check_counter = 0;

    // Ordem VND: Relocate (1) -> OrOpt2 (2) -> SwapTwo (3) -> TwoOpt (4)
    while (improved) {
        improved = false;

        // 1. Relocate
        for (int i = 1; i < n && !improved; ++i) {
            const int v_mov = tour[i];
            const int prev_i = tour[i - 1];
            const int next_i = (i + 1 < n) ? tour[i + 1] : 0;
            const int a_bypass = adj[prev_i * n + next_i];
            if (a_bypass < 0) continue;

            for (int j = 1; j < n; ++j) {
                if (j == i) continue;
                if ((++check_counter & 1023) == 0) {
                    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                    if (elapsed >= max_time_seconds) return best_cost;
                }
                if (j < i) {
                    const int left = tour[j - 1];
                    const int right = tour[j];
                    int a_in = adj[left * n + v_mov];
                    if (a_in < 0) continue;
                    int a_out = adj[v_mov * n + right];
                    if (a_out < 0) continue;

                    const int start_q = j - 1;
                    for (int k = 0; k < start_q; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[j - 1] = a_in;
                    cand_arcs[j] = a_out;
                    for (int k = j; k < i - 1; ++k) cand_arcs[k + 1] = cur_arcs[k];
                    cand_arcs[i] = a_bypass;
                    for (int k = i + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                    double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                    if (c < best_cost - 1e-7) {
                        for (int k = i; k > j; --k) tour[k] = tour[k - 1];
                        tour[j] = v_mov;
                        cur_arcs.swap(cand_arcs);
                        compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                        best_cost = prefix_sum[n];
                        improved = true;
                        break;
                    }
                } else {
                    const int left = tour[j];
                    const int right = (j + 1 < n) ? tour[j + 1] : 0;
                    int a_in = adj[left * n + v_mov];
                    if (a_in < 0) continue;
                    int a_out = adj[v_mov * n + right];
                    if (a_out < 0) continue;

                    const int start_q = i - 1;
                    for (int k = 0; k < start_q; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[i - 1] = a_bypass;
                    for (int k = i + 1; k < j; ++k) cand_arcs[k - 1] = cur_arcs[k];
                    cand_arcs[j - 1] = a_in;
                    cand_arcs[j] = a_out;
                    for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                    double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                    if (c < best_cost - 1e-7) {
                        for (int k = i; k < j; ++k) tour[k] = tour[k + 1];
                        tour[j] = v_mov;
                        cur_arcs.swap(cand_arcs);
                        compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                        best_cost = prefix_sum[n];
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (improved) continue;

        // 2. OrOpt2 (realoca bloco de 2 nós consecutivos [i, i+1])
        for (int i = 1; i < n - 1 && !improved; ++i) {
            const int v1 = tour[i];
            const int v2 = tour[i + 1];
            const int a_mid = cur_arcs[i];
            const int prev_i = tour[i - 1];
            const int next_b = (i + 2 < n) ? tour[i + 2] : 0;
            const int a_bypass = adj[prev_i * n + next_b];
            if (a_bypass < 0) continue;

            for (int j = 1; j < n; ++j) {
                if (j == i || j == i + 1) continue;
                if ((++check_counter & 1023) == 0) {
                    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                    if (elapsed >= max_time_seconds) return best_cost;
                }
                if (j < i) {
                    const int left = tour[j - 1];
                    const int right = tour[j];
                    int a_in = adj[left * n + v1];
                    if (a_in < 0) continue;
                    int a_out = adj[v2 * n + right];
                    if (a_out < 0) continue;

                    const int start_q = j - 1;
                    for (int k = 0; k < start_q; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[j - 1] = a_in;
                    cand_arcs[j] = a_mid;
                    cand_arcs[j + 1] = a_out;
                    for (int k = j; k <= i - 2; ++k) cand_arcs[k + 2] = cur_arcs[k];
                    cand_arcs[i + 1] = a_bypass;
                    for (int k = i + 2; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                    double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                    if (c < best_cost - 1e-7) {
                        for (int k = i - 1; k >= j; --k) tour[k + 2] = tour[k];
                        tour[j] = v1;
                        tour[j + 1] = v2;
                        cur_arcs.swap(cand_arcs);
                        compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                        best_cost = prefix_sum[n];
                        improved = true;
                        break;
                    }
                } else {
                    const int left = tour[j];
                    const int right = (j + 1 < n) ? tour[j + 1] : 0;
                    int a_in = adj[left * n + v1];
                    if (a_in < 0) continue;
                    int a_out = adj[v2 * n + right];
                    if (a_out < 0) continue;

                    const int start_q = i - 1;
                    for (int k = 0; k < start_q; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[i - 1] = a_bypass;
                    for (int k = i + 2; k < j; ++k) cand_arcs[k - 2] = cur_arcs[k];
                    cand_arcs[j - 2] = a_in;
                    cand_arcs[j - 1] = a_mid;
                    cand_arcs[j] = a_out;
                    for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                    double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                    if (c < best_cost - 1e-7) {
                        for (int k = i; k <= j - 2; ++k) tour[k] = tour[k + 2];
                        tour[j - 1] = v1;
                        tour[j] = v2;
                        cur_arcs.swap(cand_arcs);
                        compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                        best_cost = prefix_sum[n];
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (improved) continue;

        // 3. SwapTwo
        for (int i = 1; i < n - 1 && !improved; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if ((++check_counter & 1023) == 0) {
                    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                    if (elapsed >= max_time_seconds) return best_cost;
                }
                const int u_i = tour[i];
                const int u_j = tour[j];
                const int prev_i = tour[i - 1];
                const int next_j = (j + 1 < n) ? tour[j + 1] : 0;

                if (j == i + 1) {
                    int a1 = adj[prev_i * n + u_j];
                    if (a1 < 0) continue;
                    int a2 = adj[u_j * n + u_i];
                    if (a2 < 0) continue;
                    int a3 = adj[u_i * n + next_j];
                    if (a3 < 0) continue;
                    cand_arcs = cur_arcs;
                    cand_arcs[i - 1] = a1;
                    cand_arcs[i] = a2;
                    cand_arcs[j] = a3;
                } else {
                    const int next_i = tour[i + 1];
                    const int prev_j = tour[j - 1];
                    int a1 = adj[prev_i * n + u_j];
                    if (a1 < 0) continue;
                    int a2 = adj[u_j * n + next_i];
                    if (a2 < 0) continue;
                    int a3 = adj[prev_j * n + u_i];
                    if (a3 < 0) continue;
                    int a4 = adj[u_i * n + next_j];
                    if (a4 < 0) continue;
                    cand_arcs = cur_arcs;
                    cand_arcs[i - 1] = a1;
                    cand_arcs[i] = a2;
                    cand_arcs[j - 1] = a3;
                    cand_arcs[j] = a4;
                }

                const int start_q = i - 1;
                double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                if (c < best_cost - 1e-7) {
                    std::swap(tour[i], tour[j]);
                    cur_arcs.swap(cand_arcs);
                    compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                    best_cost = prefix_sum[n];
                    improved = true;
                    break;
                }
            }
        }
        if (improved) continue;

        // 4. TwoOpt
        for (int i = 1; i < n - 1 && !improved; ++i) {
            const int prev_node = tour[i - 1];
            for (int j = i + 1; j < n; ++j) {
                if ((++check_counter & 1023) == 0) {
                    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
                    if (elapsed >= max_time_seconds) return best_cost;
                }
                const int next_node = (j + 1 < n) ? tour[j + 1] : 0;
                int a_enter = adj[prev_node * n + tour[j]];
                if (a_enter < 0) continue;
                int a_exit = adj[tour[i] * n + next_node];
                if (a_exit < 0) continue;

                bool feasible = true;
                for (int k = j; k > i; --k) {
                    if (adj[tour[k] * n + tour[k - 1]] < 0) {
                        feasible = false;
                        break;
                    }
                }
                if (!feasible) continue;

                const int start_q = i - 1;
                for (int k = 0; k < start_q; ++k) cand_arcs[k] = cur_arcs[k];
                cand_arcs[i - 1] = a_enter;
                int pos_arc = i;
                for (int k = j; k > i; --k) {
                    cand_arcs[pos_arc++] = adj[tour[k] * n + tour[k - 1]];
                }
                cand_arcs[j] = a_exit;
                for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];

                double c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), start_q);
                if (c < best_cost - 1e-7) {
                    std::reverse(tour + i, tour + j + 1);
                    cur_arcs.swap(cand_arcs);
                    compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), start_q);
                    best_cost = prefix_sum[n];
                    improved = true;
                    break;
                }
            }
        }
    }
    return best_cost;
}

// Perturbação Ruína-e-Reconstrução viável com reinserção gulosa randomizada consciente de gatilhos
double ails_perturb_ruin_reinsert(
    const TATSPInstance* inst,
    int* tour,
    double ruin_frac,
    int rcl_k,
    uint64_t seed
) {
    const int n = inst->n;
    const int* adj = inst->adj_arc.data();
    std::mt19937_64 rng(seed);

    std::vector<int> backup_tour(tour, tour + n);
    std::vector<int> cur(tour, tour + n);
    if (n <= 4) return evaluate_tour(inst, tour);

    int target_rem = std::max(2, std::min(n - 3, static_cast<int>(std::round(ruin_frac * n))));
    std::vector<int> removed;
    removed.reserve(target_rem);

    // 1. Fase de Ruína preservando viabilidade do ciclo residual
    std::vector<int> cand_pos(n - 1);
    std::iota(cand_pos.begin(), cand_pos.end(), 1);
    std::shuffle(cand_pos.begin(), cand_pos.end(), rng);

    for (int raw_idx = 0; raw_idx < static_cast<int>(cand_pos.size()) && static_cast<int>(removed.size()) < target_rem; ++raw_idx) {
        if (static_cast<int>(cur.size()) <= 3) break;
        // Sorteia posição atual válida com bypass
        std::uniform_int_distribution<int> pdist(1, static_cast<int>(cur.size()) - 1);
        int pos = pdist(rng);
        int prev_v = cur[pos - 1];
        int next_v = (pos + 1 < static_cast<int>(cur.size())) ? cur[pos + 1] : 0;
        if (adj[prev_v * n + next_v] >= 0) {
            removed.push_back(cur[pos]);
            cur.erase(cur.begin() + pos);
        }
    }

    // 2. Fase de Reinserção gulosa randomizada avaliada com regra last-trigger
    std::shuffle(removed.begin(), removed.end(), rng);
    int stall = 0;
    while (!removed.empty() && stall < static_cast<int>(removed.size()) * 2) {
        int v = removed.back();
        removed.pop_back();

        int L = static_cast<int>(cur.size());
        std::vector<int> base_arcs(L);
        bool ok = true;
        for (int k = 0; k < L; ++k) {
            int nxt = (k + 1 < L) ? cur[k + 1] : 0;
            int a = adj[cur[k] * n + nxt];
            if (a < 0) { ok = false; break; }
            base_arcs[k] = a;
        }
        if (!ok) break;

        std::vector<double> prefix_sum(L + 1, 0.0);
        compute_prefix_costs(inst, base_arcs.data(), L, prefix_sum.data(), 0);

        struct InsCand {
            double cost;
            int pos;
        };
        std::vector<InsCand> ins_cands;
        ins_cands.reserve(L);
        std::vector<int> tmp_arcs(L + 1);

        for (int p = 1; p <= L; ++p) {
            int left = cur[p - 1];
            int right = (p < L) ? cur[p] : 0;
            int a_in = adj[left * n + v];
            if (a_in < 0) continue;
            int a_out = adj[v * n + right];
            if (a_out < 0) continue;

            for (int k = 0; k < p - 1; ++k) tmp_arcs[k] = base_arcs[k];
            tmp_arcs[p - 1] = a_in;
            tmp_arcs[p] = a_out;
            for (int k = p; k < L; ++k) tmp_arcs[k + 1] = base_arcs[k];

            double c = evaluate_from_prefix(inst, tmp_arcs.data(), L + 1, prefix_sum.data(), p - 1);
            ins_cands.push_back(InsCand{c, p});
        }

        if (ins_cands.empty()) {
            // Devolve v ao início da fila para tentar após outras inserções
            removed.insert(removed.begin(), v);
            ++stall;
            continue;
        }

        stall = 0;
        std::sort(ins_cands.begin(), ins_cands.end(), [](const InsCand& a, const InsCand& b) {
            return a.cost < b.cost;
        });
        int k_limit = std::min(static_cast<int>(ins_cands.size()), std::max(1, rcl_k));
        std::uniform_int_distribution<int> cdist(0, k_limit - 1);
        int chosen_pos = ins_cands[cdist(rng)].pos;
        cur.insert(cur.begin() + chosen_pos, v);
    }

    // 3. Caso o grafo esparso impeça reinserir algum nó na ordem sorteada, restaura e aplica kicks aleatórios viáveis
    if (static_cast<int>(cur.size()) != n) {
        std::copy(backup_tour.begin(), backup_tour.end(), tour);
    } else {
        std::copy(cur.begin(), cur.end(), tour);
    }

    // Garante diversificação adicional via k movimentos aleatórios viáveis (útil sobretudo quando C2 reduz remoções)
    int n_kicks = std::max(3, std::min(8, n / 10));
    int done_kicks = 0;
    for (int attempt = 0; attempt < n_kicks * 25 && done_kicks < n_kicks; ++attempt) {
        std::uniform_int_distribution<int> pdist(1, n - 1);
        int i = pdist(rng);
        int j = pdist(rng);
        if (i == j) continue;
        if ((attempt & 1) == 0) {
            // Relocate viável
            int v_mov = tour[i];
            int prev_i = tour[i - 1];
            int next_i = (i + 1 < n) ? tour[i + 1] : 0;
            if (adj[prev_i * n + next_i] < 0) continue;
            if (j < i) {
                if (adj[tour[j - 1] * n + v_mov] < 0 || adj[v_mov * n + tour[j]] < 0) continue;
                for (int k = i; k > j; --k) tour[k] = tour[k - 1];
                tour[j] = v_mov;
                ++done_kicks;
            } else {
                int right = (j + 1 < n) ? tour[j + 1] : 0;
                if (adj[tour[j] * n + v_mov] < 0 || adj[v_mov * n + right] < 0) continue;
                for (int k = i; k < j; ++k) tour[k] = tour[k + 1];
                tour[j] = v_mov;
                ++done_kicks;
            }
        } else {
            // Swap viável
            if (i > j) std::swap(i, j);
            int u_i = tour[i], u_j = tour[j];
            int prev_i = tour[i - 1];
            int next_j = (j + 1 < n) ? tour[j + 1] : 0;
            if (j == i + 1) {
                if (adj[prev_i * n + u_j] >= 0 && adj[u_j * n + u_i] >= 0 && adj[u_i * n + next_j] >= 0) {
                    std::swap(tour[i], tour[j]);
                    ++done_kicks;
                }
            } else {
                if (adj[prev_i * n + u_j] >= 0 && adj[u_j * n + tour[i + 1]] >= 0 &&
                    adj[tour[j - 1] * n + u_i] >= 0 && adj[u_i * n + next_j] >= 0) {
                    std::swap(tour[i], tour[j]);
                    ++done_kicks;
                }
            }
        }
    }

    return evaluate_tour(inst, tour);
}

// Path Relinking direcionado: move tour_out passo a passo de tour_a até guide_b via Relocate viáveis
double ails_path_relink(
    const TATSPInstance* inst,
    const int* tour_a,
    const int* guide_b,
    int* out_best_tour,
    int max_steps,
    double max_time_seconds
) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    const int n = inst->n;
    const int* adj = inst->adj_arc.data();

    std::vector<int> cur(tour_a, tour_a + n);
    std::vector<int> pos_b(n);
    for (int idx = 0; idx < n; ++idx) pos_b[guide_b[idx]] = idx;

    std::copy(cur.begin(), cur.end(), out_best_tour);
    double best_pr_cost = std::numeric_limits<double>::infinity();
    bool found_intermediate = false;

    std::vector<int> cur_arcs(n);
    std::vector<int> cand_arcs(n);
    std::vector<double> prefix_sum(n + 1, 0.0);

    for (int step = 0; step < max_steps; ++step) {
        double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (elapsed >= max_time_seconds) break;

        if (!tour_nodes_to_arcs(inst, cur.data(), cur_arcs.data())) break;
        compute_prefix_costs(inst, cur_arcs.data(), n, prefix_sum.data(), 0);

        int best_i = -1, best_j = -1;
        double best_step_cost = std::numeric_limits<double>::infinity();

        for (int i = 1; i < n; ++i) {
            int v = cur[i];
            if (i == pos_b[v]) continue;
            int prev_i = cur[i - 1];
            int next_i = (i + 1 < n) ? cur[i + 1] : 0;
            int a_bypass = adj[prev_i * n + next_i];
            if (a_bypass < 0) continue;

            // Tenta mover v diretamente para sua posição em guide_b (ou até ±2 posições vizinhas se bloqueado)
            int j_center = pos_b[v];
            for (int delta : {0, -1, 1, -2, 2}) {
                int j = j_center + delta;
                if (j < 1 || j >= n || j == i) continue;
                if (std::abs(j - j_center) >= std::abs(i - j_center)) continue;

                double c = std::numeric_limits<double>::infinity();
                if (j < i) {
                    int a_in = adj[cur[j - 1] * n + v];
                    if (a_in < 0) continue;
                    int a_out = adj[v * n + cur[j]];
                    if (a_out < 0) continue;
                    for (int k = 0; k < j - 1; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[j - 1] = a_in;
                    cand_arcs[j] = a_out;
                    for (int k = j; k < i - 1; ++k) cand_arcs[k + 1] = cur_arcs[k];
                    cand_arcs[i] = a_bypass;
                    for (int k = i + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];
                    c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), j - 1);
                } else {
                    int right = (j + 1 < n) ? cur[j + 1] : 0;
                    int a_in = adj[cur[j] * n + v];
                    if (a_in < 0) continue;
                    int a_out = adj[v * n + right];
                    if (a_out < 0) continue;
                    for (int k = 0; k < i - 1; ++k) cand_arcs[k] = cur_arcs[k];
                    cand_arcs[i - 1] = a_bypass;
                    for (int k = i + 1; k < j; ++k) cand_arcs[k - 1] = cur_arcs[k];
                    cand_arcs[j - 1] = a_in;
                    cand_arcs[j] = a_out;
                    for (int k = j + 1; k < n; ++k) cand_arcs[k] = cur_arcs[k];
                    c = evaluate_from_prefix(inst, cand_arcs.data(), n, prefix_sum.data(), i - 1);
                }

                if (c < best_step_cost) {
                    best_step_cost = c;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        if (best_i < 0) break;

        int v_mov = cur[best_i];
        if (best_j < best_i) {
            for (int k = best_i; k > best_j; --k) cur[k] = cur[k - 1];
        } else {
            for (int k = best_i; k < best_j; ++k) cur[k] = cur[k + 1];
        }
        cur[best_j] = v_mov;

        // Só contabiliza intermediários estritamente diferentes dos extremos
        int diff_b = 0;
        for (int k = 1; k < n; ++k) {
            if (cur[k] != guide_b[k]) ++diff_b;
        }
        if (diff_b >= 2 && best_step_cost < best_pr_cost) {
            best_pr_cost = best_step_cost;
            std::copy(cur.begin(), cur.end(), out_best_tour);
            found_intermediate = true;
        }
    }

    if (!found_intermediate) {
        return evaluate_tour(inst, out_best_tour);
    }
    return best_pr_cost;
}

// Perturbação MIP guiada por Memória Adaptativa Elite e Ganho Líquido Assimétrico dos Gatilhos
void compute_elite_mip_bias_costs(
    const TATSPInstance* inst,
    const double* elite_pos_avg,
    const double* elite_arc_freq,
    double alpha_rel,
    double beta_dist,
    double freq_weight,
    double explore_rate,
    uint64_t seed,
    double* out_modified_costs
) {
    const int n = inst->n;
    const int m = inst->m;
    const double* base = inst->base_cost.data();

    std::memcpy(out_modified_costs, base, sizeof(double) * m);
    std::mt19937_64 rng(seed);

    // 1. Constrói prior posicional a partir das posições médias elite com perturbação controlada por explore_rate
    std::vector<std::pair<double, int>> noisy_pos(n);
    std::normal_distribution<double> ndist(0.0, std::max(0.02, explore_rate * static_cast<double>(n) * 0.5));
    noisy_pos[0] = {-1e9, 0};
    for (int v = 1; v < n; ++v) {
        noisy_pos[v] = {elite_pos_avg[v] + ndist(rng), v};
    }
    std::sort(noisy_pos.begin(), noisy_pos.end());

    std::vector<int> pos(n);
    for (int idx = 0; idx < n; ++idx) {
        pos[noisy_pos[idx].second] = idx;
    }

    // 2. Pré-computa probabilidades cíclicas direcionais p_ij e 1 / d^beta
    std::vector<int> cyc_dist(static_cast<size_t>(n) * n, 1);
    std::vector<double> p_node(static_cast<size_t>(n) * n, 1.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i != j) {
                int diff = std::abs(pos[i] - pos[j]);
                int d = std::min(diff, n - diff);
                cyc_dist[i * n + j] = d;
                p_node[i * n + j] = 1.0 / static_cast<double>(d);
            }
        }
    }

    std::vector<double> inv_d_beta(n + 1, 1.0);
    for (int d = 1; d <= n; ++d) {
        inv_d_beta[d] = 1.0 / std::pow(static_cast<double>(d), beta_dist);
    }

    // 3. Viés assimétrico pelo ganho líquido real da relação: delta_r = c(r) - c(b)
    //    Gatilho vantajoso (delta_r < 0) reduz custo; gatilho caro (delta_r > 0) penaliza.
    for (const Relation& rel : inst->relations) {
        // Favorece ordenação onde o gatilho precede o alvo no prior posicional
        double dir_factor = (pos[rel.a1] < pos[rel.b1]) ? 1.0 : 0.25;
        double p_a = p_node[rel.a1 * n + rel.a2];
        double p_b = p_node[rel.b1 * n + rel.b2];
        double p_r = p_a * p_b * inv_d_beta[cyc_dist[rel.a2 * n + rel.b1]] * dir_factor;
        double net_delta = rel.cost - base[rel.target_arc];

        double adj_val = alpha_rel * p_r * net_delta;
        out_modified_costs[rel.trigger_arc] += adj_val;
        out_modified_costs[rel.target_arc] += adj_val;
    }

    // 4. Ajuste de memória de frequência elite (positivo para diversificação; negativo para intensificação)
    for (int e = 0; e < m; ++e) {
        double delta_f = freq_weight * elite_arc_freq[e] * std::abs(base[e]);
        out_modified_costs[e] += delta_f;
    }
}

} // extern "C"
