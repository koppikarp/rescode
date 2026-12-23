// Fast C++17 core for RESCODE v2:
// 1. Exact O(L) Dinucleotide-Coupled Transfer-Matrix Synonymous Stop-Null
// 2. Exact Dinucleotide-Coupled Forward-Backward Conditioned Shadowing Theorem
// 3. Exact O(L) MDL-Kadane Optimal-Interval Segmentation
// 4. Fast alignment codon-level 4D / NSR-4D / stop-count profiler
// 5. Exact 61-state symmetric eigensolver & rerooted conditional Felsenstein pruning

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// Exact Householder tridiagonalization + implicit QL symmetric eigensolver (Numerical Recipes / LAPACK tqli)
// Computes eigenvalues d[0..n-1] and eigenvectors z[row*n + col] for real symmetric a[row*n + col].
void sym_tred2_tqli(int n, std::vector<double>& a, std::vector<double>& d, std::vector<double>& e) {
    if (n <= 0) {
        d.clear();
        e.clear();
        return;
    }
    d.assign(n, 0.0);
    e.assign(n, 0.0);

    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) {
                scale += std::abs(a[i * n + k]);
            }
            if (scale == 0.0) {
                e[i] = a[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    a[i * n + k] /= scale;
                    h += a[i * n + k] * a[i * n + k];
                }
                double f = a[i * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    a[j * n + i] = a[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += a[j * n + k] * a[i * n + k];
                    for (int k = j + 1; k <= l; ++k) g += a[k * n + j] * a[i * n + k];
                    e[j] = g / h;
                    f += e[j] * a[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = a[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; ++k) {
                        a[j * n + k] -= (f * e[k] + g * a[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = a[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (int j = 0; j < i; ++j) {
                double g = 0.0;
                for (int k = 0; k < i; ++k) g += a[i * n + k] * a[k * n + j];
                for (int k = 0; k < i; ++k) a[k * n + j] -= g * a[k * n + i];
            }
        }
        d[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for (int j = 0; j < i; ++j) {
            a[j * n + i] = 0.0;
            a[i * n + j] = 0.0;
        }
    }

    // Shift e left so e[0..n-2] hold off-diagonals
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        while (true) {
            int m = l;
            for (; m < n - 1; ++m) {
                double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
            double s = 1.0;
            double c = 1.0;
            double p = 0.0;
            int i;
            for (i = m - 1; i >= l; --i) {
                double f = s * e[i];
                double b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    double t = a[k * n + (i + 1)];
                    a[k * n + (i + 1)] = s * a[k * n + i] + c * t;
                    a[k * n + i] = c * a[k * n + i] - s * t;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

inline double dinuc_weight(const double* dinuc_w, int cc, int cn) {
    if (!dinuc_w || cc < 0 || cc >= 64 || cn < 0 || cn >= 64) return 1.0;
    return dinuc_w[((cc & 3) << 2) | (cn >> 4)];
}

inline int safe_pair_stop(const uint8_t* pair_stop, int cc, int cn) {
    if (cc < 0 || cc >= 64 || cn < 0 || cn >= 64) return 0;
    return static_cast<int>(pair_stop[(cc << 6) | cn]);
}

inline int safe_single_stop(const uint8_t* single_m0, int c) {
    if (c < 0 || c >= 64) return 0;
    return static_cast<int>(single_m0[c]);
}

} // namespace

extern "C" {

// Exact dinucleotide-coupled log2 P_0(S_f = 0 | a_0, q_hat, dinuc_w) = log2(Z_zero) - log2(Z_unmasked)
// and per-codon bits b_t = log2(Z_unmasked_t) - log2(Z_zero_t), summing to -log2 P_0(S_f = 0).
// Supports arbitrary max_states >= 1 (e.g., 7-codon amino acids in Candida / Scenedesmus codes)
// and safely ignores gap sentinel codons (< 0).
double tm_zero_stop_log2p_di_ms(
    int32_t n_cod,
    int32_t max_states,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_step_bits
) {
    if (n_cod <= 0 || max_states <= 0) return 0.0;
    const size_t S = static_cast<size_t>(max_states);
    std::vector<double> a_z(S, 0.0);
    std::vector<double> a_u(S, 0.0);
    std::vector<double> nxt_z(S, 0.0);
    std::vector<double> nxt_u(S, 0.0);

    int ns0 = std::clamp(n_states[0], 0, max_states);
    double zz0 = 0.0;
    double zu0 = 0.0;
    for (int j = 0; j < ns0; ++j) {
        double p = syn_probs[j];
        a_u[j] = p;
        zu0 += p;
        double pz = p;
        if (n_cod == 1 && is_m0 && safe_single_stop(single_m0, syn_codons[j])) pz = 0.0;
        a_z[j] = pz;
        zz0 += pz;
    }
    if (zu0 <= 0.0 || zz0 <= 0.0) {
        if (out_step_bits) {
            for (int t = 0; t < n_cod; ++t) out_step_bits[t] = 1e6;
        }
        return -1e9;
    }
    double b0 = std::log2(zu0) - std::log2(zz0);
    double log2p = -b0;
    if (out_step_bits) out_step_bits[0] = b0;
    for (int j = 0; j < ns0; ++j) {
        a_z[j] /= zz0;
        a_u[j] /= zu0;
    }

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;

        double zz = 0.0;
        double zu = 0.0;
        for (int jn = 0; jn < nsn; ++jn) {
            int cn = c_nxt[jn];
            double pn = p_nxt[jn];
            double acc_z = 0.0;
            double acc_u = 0.0;
            bool blocked_term = (is_m0 && (t + 1 == n_cod - 1) && safe_single_stop(single_m0, cn));
            for (int jc = 0; jc < nst; ++jc) {
                int cc = c_cur[jc];
                double dw = dinuc_weight(dinuc_w, cc, cn);
                acc_u += a_u[jc] * dw;
                if (!blocked_term && safe_pair_stop(pair_stop, cc, cn) == 0) {
                    acc_z += a_z[jc] * dw;
                }
            }
            double vu = acc_u * pn;
            double vz = acc_z * pn;
            nxt_u[jn] = vu;
            nxt_z[jn] = vz;
            zu += vu;
            zz += vz;
        }
        if (zu <= 0.0 || zz <= 0.0) {
            if (out_step_bits) {
                out_step_bits[t + 1] = 1e6;
                for (int r = t + 2; r < n_cod; ++r) out_step_bits[r] = 0.0;
            }
            return -1e9;
        }
        double bits = std::log2(zu) - std::log2(zz);
        log2p -= bits;
        if (out_step_bits) out_step_bits[t + 1] = bits;
        for (int jn = 0; jn < nsn; ++jn) {
            a_u[jn] = nxt_u[jn] / zu;
            a_z[jn] = nxt_z[jn] / zz;
        }
    }
    return log2p;
}

double tm_zero_stop_log2p_di(
    int32_t n_cod,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_step_bits
) {
    return tm_zero_stop_log2p_di_ms(
        n_cod, 6, n_states, syn_codons, syn_probs, dinuc_w, pair_stop, single_m0, is_m0, out_step_bits
    );
}

double tm_zero_stop_log2p(
    int32_t n_cod,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_step_bits
) {
    return tm_zero_stop_log2p_di_ms(
        n_cod, 6, n_states, syn_codons, syn_probs, nullptr, pair_stop, single_m0, is_m0, out_step_bits
    );
}

// Compute normalized log2(P_0(S_f = k | a_0, q_hat, dinuc_w)) = log2(Z_k) - log2(Z_unmasked)
void tm_stop_tail_log2_pmf_di_ms(
    int32_t n_cod,
    int32_t max_k,
    int32_t max_states,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_log2_pmf
) {
    if (n_cod <= 0 || max_k < 0 || max_states <= 0) return;
    const size_t K = static_cast<size_t>(max_k) + 1;
    const size_t S = static_cast<size_t>(max_states);
    std::vector<double> cur(K * S, 0.0);
    std::vector<double> nxt(K * S, 0.0);
    std::vector<double> u_cur(S, 0.0);
    std::vector<double> u_nxt(S, 0.0);

    int ns0 = std::clamp(n_states[0], 0, max_states);
    for (int j = 0; j < ns0; ++j) {
        cur[j] = syn_probs[j];
        u_cur[j] = syn_probs[j];
    }

    double acc_log2_scale = 0.0;
    double acc_log2_u = 0.0;

    for (int t = 0; t < n_cod - 1; ++t) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        std::fill(u_nxt.begin(), u_nxt.end(), 0.0);
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                u_nxt[jn] += u_cur[jc] * pn;
                int st = safe_pair_stop(pair_stop, cc, cn);
                if (st == 0) {
                    for (size_t k = 0; k < K; ++k) {
                        nxt[k * S + jn] += cur[k * S + jc] * pn;
                    }
                } else {
                    for (size_t k = 0; k + 1 < K; ++k) {
                        nxt[(k + 1) * S + jn] += cur[k * S + jc] * pn;
                    }
                }
            }
        }

        double maxv = 0.0;
        for (double v : nxt) {
            if (v > maxv) maxv = v;
        }
        if (maxv > 0.0 && (maxv < 1e-100 || maxv > 1e100)) {
            double inv = 1.0 / maxv;
            for (double& v : nxt) v *= inv;
            acc_log2_scale += std::log2(maxv);
        }
        cur.swap(nxt);

        double sum_u = 0.0;
        for (int jn = 0; jn < nsn; ++jn) sum_u += u_nxt[jn];
        if (sum_u > 0.0) {
            acc_log2_u += std::log2(sum_u);
            double inv_u = 1.0 / sum_u;
            for (int jn = 0; jn < nsn; ++jn) u_cur[jn] = u_nxt[jn] * inv_u;
        } else {
            std::fill(u_cur.begin(), u_cur.end(), 0.0);
        }
    }

    if (is_m0) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        int nsl = std::clamp(n_states[n_cod - 1], 0, max_states);
        const int32_t* c_last = syn_codons + static_cast<size_t>(n_cod - 1) * S;
        for (int jl = 0; jl < nsl; ++jl) {
            int st = safe_single_stop(single_m0, c_last[jl]);
            if (st == 0) {
                for (size_t k = 0; k < K; ++k) nxt[k * S + jl] = cur[k * S + jl];
            } else {
                for (size_t k = 0; k + 1 < K; ++k) nxt[(k + 1) * S + jl] = cur[k * S + jl];
            }
        }
        cur.swap(nxt);
    }

    double sum_u_end = 0.0;
    int nsl = std::clamp(n_states[n_cod - 1], 0, max_states);
    for (int j = 0; j < nsl; ++j) sum_u_end += u_cur[j];
    double log2_Z0 = (sum_u_end > 0.0) ? (std::log2(sum_u_end) + acc_log2_u) : 0.0;

    for (size_t k = 0; k < K; ++k) {
        double s = 0.0;
        for (int j = 0; j < nsl; ++j) s += cur[k * S + j];
        if (s > 0.0) {
            out_log2_pmf[k] = std::log2(s) + acc_log2_scale - log2_Z0;
        } else {
            out_log2_pmf[k] = -1e9;
        }
    }
}

void tm_stop_tail_log2_pmf_di(
    int32_t n_cod,
    int32_t max_k,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_log2_pmf
) {
    tm_stop_tail_log2_pmf_di_ms(
        n_cod, max_k, 6, n_states, syn_codons, syn_probs, dinuc_w, pair_stop, single_m0, is_m0, out_log2_pmf
    );
}

void tm_stop_tail_log2_pmf(
    int32_t n_cod,
    int32_t max_k,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double* out_log2_pmf
) {
    tm_stop_tail_log2_pmf_di_ms(
        n_cod, max_k, 6, n_states, syn_codons, syn_probs, nullptr, pair_stop, single_m0, is_m0, out_log2_pmf
    );
}

// Exact expected stops E_{Gamma_0^di}[S_f] under dinucleotide coupling via forward-backward on unmasked lattice.
double tm_expected_stops_di_ms(
    int32_t n_cod,
    int32_t max_states,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0
) {
    if (n_cod <= 0 || max_states <= 0) return 0.0;
    const size_t S = static_cast<size_t>(max_states);
    std::vector<double> alpha(static_cast<size_t>(n_cod) * S, 0.0);
    std::vector<double> beta(static_cast<size_t>(n_cod) * S, 0.0);

    int ns0 = std::clamp(n_states[0], 0, max_states);
    double s0 = 0.0;
    for (int j = 0; j < ns0; ++j) {
        alpha[j] = syn_probs[j];
        s0 += alpha[j];
    }
    if (s0 <= 0.0) return 0.0;
    for (int j = 0; j < ns0; ++j) alpha[j] /= s0;

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        const double* ac = alpha.data() + static_cast<size_t>(t) * S;
        double* an = alpha.data() + static_cast<size_t>(t + 1) * S;
        double sv = 0.0;
        for (int jn = 0; jn < nsn; ++jn) {
            int cn = c_nxt[jn];
            double acc = 0.0;
            for (int jc = 0; jc < nst; ++jc) {
                acc += ac[jc] * dinuc_weight(dinuc_w, c_cur[jc], cn);
            }
            an[jn] = acc * p_nxt[jn];
            sv += an[jn];
        }
        if (sv <= 0.0) return 0.0;
        for (int jn = 0; jn < nsn; ++jn) an[jn] /= sv;
    }

    int nsl = std::clamp(n_states[n_cod - 1], 0, max_states);
    for (int j = 0; j < nsl; ++j) beta[static_cast<size_t>(n_cod - 1) * S + j] = 1.0;

    for (int t = n_cod - 2; t >= 0; --t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        double* bc = beta.data() + static_cast<size_t>(t) * S;
        const double* bn = beta.data() + static_cast<size_t>(t + 1) * S;
        double sv = 0.0;
        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            double acc = 0.0;
            for (int jn = 0; jn < nsn; ++jn) {
                acc += p_nxt[jn] * dinuc_weight(dinuc_w, cc, c_nxt[jn]) * bn[jn];
            }
            bc[jc] = acc;
            sv += acc;
        }
        if (sv <= 0.0) return 0.0;
        for (int jc = 0; jc < nst; ++jc) bc[jc] /= sv;
    }

    double exp_s = 0.0;
    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        const double* ac = alpha.data() + static_cast<size_t>(t) * S;
        const double* bn = beta.data() + static_cast<size_t>(t + 1) * S;
        double norm = 0.0;
        double num = 0.0;
        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double m = ac[jc] * p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn) * bn[jn];
                norm += m;
                if (safe_pair_stop(pair_stop, cc, cn)) num += m;
            }
        }
        if (norm > 0.0) exp_s += num / norm;
    }

    if (is_m0) {
        const int32_t* c_last = syn_codons + static_cast<size_t>(n_cod - 1) * S;
        const double* al = alpha.data() + static_cast<size_t>(n_cod - 1) * S;
        for (int j = 0; j < nsl; ++j) {
            if (safe_single_stop(single_m0, c_last[j])) exp_s += al[j];
        }
    }
    return exp_s;
}

double tm_expected_stops_di(
    int32_t n_cod,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0
) {
    return tm_expected_stops_di_ms(
        n_cod, 6, n_states, syn_codons, syn_probs, dinuc_w, pair_stop, single_m0, is_m0
    );
}

// Exact O(L) dinucleotide-coupled tilted partition function log2(Z_f(beta) / Z_0)
// where each stop contributes factor exp(-beta). Never underflows for any L or beta >= 0.
double tm_tilted_log2_z_di_ms(
    int32_t n_cod,
    int32_t max_states,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop,
    const uint8_t* single_m0,
    int32_t is_m0,
    double beta
) {
    if (n_cod <= 0 || max_states <= 0) return 0.0;
    const size_t S = static_cast<size_t>(max_states);
    const double w_stop = std::exp(-beta);
    auto eval_z = [&](double stop_fac) -> double {
        std::vector<double> a(S, 0.0);
        std::vector<double> nxt(S, 0.0);
        double log2_scale = 0.0;
        int ns0 = std::clamp(n_states[0], 0, max_states);
        double mx = 0.0;
        for (int i = 0; i < ns0; ++i) {
            int c0 = syn_codons[i];
            double w = syn_probs[i];
            if (n_cod == 1 && is_m0 && safe_single_stop(single_m0, c0)) w *= stop_fac;
            a[i] = w;
            if (w > mx) mx = w;
        }
        if (mx <= 0.0) return -1e9;
        for (int i = 0; i < ns0; ++i) a[i] /= mx;
        log2_scale += std::log2(mx);

        for (int t = 0; t < n_cod - 1; ++t) {
            int nst = std::clamp(n_states[t], 0, max_states);
            int nsn = std::clamp(n_states[t + 1], 0, max_states);
            const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
            const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
            const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
            double m_nxt = 0.0;
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pj = p_nxt[jn];
                double s_term = (is_m0 && (t + 1 == n_cod - 1) && safe_single_stop(single_m0, cn)) ? stop_fac : 1.0;
                double acc = 0.0;
                for (int jc = 0; jc < nst; ++jc) {
                    if (a[jc] == 0.0) continue;
                    int cc = c_cur[jc];
                    double dw = dinuc_weight(dinuc_w, cc, cn);
                    double sf = safe_pair_stop(pair_stop, cc, cn) ? stop_fac : 1.0;
                    acc += a[jc] * dw * sf;
                }
                double val = acc * pj * s_term;
                nxt[jn] = val;
                if (val > m_nxt) m_nxt = val;
            }
            if (m_nxt <= 0.0) return -1e9;
            double inv_m = 1.0 / m_nxt;
            for (int jn = 0; jn < nsn; ++jn) a[jn] = nxt[jn] * inv_m;
            log2_scale += std::log2(m_nxt);
        }
        int nsl = std::clamp(n_states[n_cod - 1], 0, max_states);
        double tot = 0.0;
        for (int j = 0; j < nsl; ++j) tot += a[j];
        if (tot <= 0.0) return -1e9;
        return log2_scale + std::log2(tot);
    };
    double lz_beta = eval_z(w_stop);
    double lz_0 = eval_z(1.0);
    if (lz_beta <= -5e8 || lz_0 <= -5e8) return -1e9;
    return lz_beta - lz_0;
}

// Exact Dinucleotide-Coupled Conditioned Shadowing Theorem via Forward-Backward:
// Compute E_{Gamma_0^di}[S_{f'} | S_f = target_k] under q_hat and dinuc_w.
double tm_conditioned_shadow_expectation_di_ms(
    int32_t n_cod,
    int32_t target_k,
    int32_t max_states,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop_f,
    const uint8_t* single_m0_f,
    int32_t is_m0_f,
    const uint8_t* pair_stop_fp,
    const uint8_t* single_m0_fp,
    int32_t is_m0_fp
) {
    if (n_cod <= 0 || target_k < 0 || max_states <= 0) return -1.0;
    const size_t K = static_cast<size_t>(target_k) + 1;
    const size_t S = static_cast<size_t>(max_states);
    const size_t stride = K * S;
    std::vector<double> alpha(static_cast<size_t>(n_cod) * stride, 0.0);
    std::vector<double> beta(static_cast<size_t>(n_cod) * stride, 0.0);

    int ns0 = std::clamp(n_states[0], 0, max_states);
    for (int j = 0; j < ns0; ++j) {
        alpha[j] = syn_probs[j];
    }

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        const double* a_cur = alpha.data() + static_cast<size_t>(t) * stride;
        double* a_nxt = alpha.data() + static_cast<size_t>(t + 1) * stride;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st = safe_pair_stop(pair_stop_f, cc, cn);
                if (st == 0) {
                    for (size_t k = 0; k < K; ++k) {
                        a_nxt[k * S + jn] += a_cur[k * S + jc] * pn;
                    }
                } else {
                    for (size_t k = 0; k + 1 < K; ++k) {
                        a_nxt[(k + 1) * S + jn] += a_cur[k * S + jc] * pn;
                    }
                }
            }
        }
        double sumv = 0.0;
        for (size_t i = 0; i < stride; ++i) sumv += a_nxt[i];
        if (sumv <= 0.0) return -1.0;
        double inv = 1.0 / sumv;
        for (size_t i = 0; i < stride; ++i) a_nxt[i] *= inv;
    }

    int nsl = std::clamp(n_states[n_cod - 1], 0, max_states);
    const int32_t* c_last = syn_codons + static_cast<size_t>(n_cod - 1) * S;
    double* b_last = beta.data() + static_cast<size_t>(n_cod - 1) * stride;
    for (int jl = 0; jl < nsl; ++jl) {
        int st_last = is_m0_f ? safe_single_stop(single_m0_f, c_last[jl]) : 0;
        int k_req = target_k - st_last;
        if (k_req >= 0 && static_cast<size_t>(k_req) < K) {
            b_last[static_cast<size_t>(k_req) * S + jl] = 1.0;
        }
    }

    for (int t = n_cod - 2; t >= 0; --t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        double* b_cur = beta.data() + static_cast<size_t>(t) * stride;
        const double* b_nxt = beta.data() + static_cast<size_t>(t + 1) * stride;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st = safe_pair_stop(pair_stop_f, cc, cn);
                if (st == 0) {
                    for (size_t k = 0; k < K; ++k) {
                        b_cur[k * S + jc] += pn * b_nxt[k * S + jn];
                    }
                } else {
                    for (size_t k = 0; k + 1 < K; ++k) {
                        b_cur[k * S + jc] += pn * b_nxt[(k + 1) * S + jn];
                    }
                }
            }
        }
        double sumv = 0.0;
        for (size_t i = 0; i < stride; ++i) sumv += b_cur[i];
        if (sumv <= 0.0) return -1.0;
        double inv = 1.0 / sumv;
        for (size_t i = 0; i < stride; ++i) b_cur[i] *= inv;
    }

    double expected_fp = 0.0;
    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = std::clamp(n_states[t], 0, max_states);
        int nsn = std::clamp(n_states[t + 1], 0, max_states);
        const int32_t* c_cur = syn_codons + static_cast<size_t>(t) * S;
        const int32_t* c_nxt = syn_codons + static_cast<size_t>(t + 1) * S;
        const double* p_nxt = syn_probs + static_cast<size_t>(t + 1) * S;
        const double* a_cur = alpha.data() + static_cast<size_t>(t) * stride;
        const double* b_nxt = beta.data() + static_cast<size_t>(t + 1) * stride;

        double norm = 0.0;
        double num = 0.0;
        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st_f = safe_pair_stop(pair_stop_f, cc, cn);
                int st_fp = safe_pair_stop(pair_stop_fp, cc, cn);
                double edge_mass = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    size_t kn = k + static_cast<size_t>(st_f);
                    if (kn < K) {
                        edge_mass += a_cur[k * S + jc] * pn * b_nxt[kn * S + jn];
                    }
                }
                norm += edge_mass;
                if (st_fp) num += edge_mass;
            }
        }
        if (norm <= 0.0) return -1.0;
        expected_fp += num / norm;
    }

    if (is_m0_fp) {
        const double* a_last = alpha.data() + static_cast<size_t>(n_cod - 1) * stride;
        double norm = 0.0;
        double num = 0.0;
        for (int jl = 0; jl < nsl; ++jl) {
            int cl = c_last[jl];
            double m = 0.0;
            for (size_t k = 0; k < K; ++k) {
                m += a_last[k * S + jl] * b_last[k * S + jl];
            }
            norm += m;
            if (safe_single_stop(single_m0_fp, cl)) num += m;
        }
        if (norm <= 0.0) return -1.0;
        expected_fp += num / norm;
    }

    return expected_fp;
}

double tm_conditioned_shadow_expectation_di(
    int32_t n_cod,
    int32_t target_k,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const double* dinuc_w,
    const uint8_t* pair_stop_f,
    const uint8_t* single_m0_f,
    int32_t is_m0_f,
    const uint8_t* pair_stop_fp,
    const uint8_t* single_m0_fp,
    int32_t is_m0_fp
) {
    return tm_conditioned_shadow_expectation_di_ms(
        n_cod, target_k, 6, n_states, syn_codons, syn_probs, dinuc_w,
        pair_stop_f, single_m0_f, is_m0_f, pair_stop_fp, single_m0_fp, is_m0_fp
    );
}

double tm_conditioned_shadow_expectation(
    int32_t n_cod,
    int32_t target_k,
    const int32_t* n_states,
    const int32_t* syn_codons,
    const double* syn_probs,
    const uint8_t* pair_stop_f,
    const uint8_t* single_m0_f,
    int32_t is_m0_f,
    const uint8_t* pair_stop_fp,
    const uint8_t* single_m0_fp,
    int32_t is_m0_fp
) {
    return tm_conditioned_shadow_expectation_di_ms(
        n_cod, target_k, 6, n_states, syn_codons, syn_probs, nullptr,
        pair_stop_f, single_m0_f, is_m0_f, pair_stop_fp, single_m0_fp, is_m0_fp
    );
}

// Expose symmetric eigensolver for parity verification
void ctmc_sym_eigh(
    int32_t N,
    const double* sym_mat,
    double* out_evals,
    double* out_evecs
) {
    if (N <= 0) return;
    const size_t NN = static_cast<size_t>(N) * static_cast<size_t>(N);
    std::vector<double> a(sym_mat, sym_mat + NN);
    std::vector<double> d, e;
    sym_tred2_tqli(N, a, d, e);
    for (int i = 0; i < N; ++i) out_evals[i] = std::min(0.0, d[i]);
    std::copy(a.begin(), a.end(), out_evecs);
}

// Evaluate exact eigendecompositions for a batch of n_mats symmetric N x N matrices S_h
void ctmc_batch_eigh(
    int32_t n_mats,
    int32_t N,
    const double* sym_mats,
    double* out_evals,
    double* out_evecs
) {
    if (n_mats <= 0 || N <= 0) return;
    const size_t NN = static_cast<size_t>(N) * static_cast<size_t>(N);
    std::vector<double> a(NN);
    std::vector<double> d, e;
    for (int m = 0; m < n_mats; ++m) {
        const double* src = sym_mats + static_cast<size_t>(m) * NN;
        std::copy(src, src + NN, a.begin());
        sym_tred2_tqli(N, a, d, e);
        double* ev_out = out_evals + static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int i = 0; i < N; ++i) ev_out[i] = (d[i] > 0.0 && d[i] < 1e-11) ? 0.0 : std::min(0.0, d[i]);
        std::copy(a.begin(), a.end(), out_evecs + static_cast<size_t>(m) * NN);
    }
}

// Rerooted conditional Felsenstein pruning over all columns using precomputed eigendecompositions
// plus subtraction-free uniformization on short branches (when sym_all != nullptr and alpha * t < 0.5).
void ctmc_rerooted_cond_loglik_unif(
    int32_t N,
    int32_t n_unique_h,
    const double* evals_all,      // [n_unique_h * N]
    const double* evecs_all,      // [n_unique_h * N * N] (eigenvectors as columns: evecs[row * N + col])
    const double* pi_sqrt_all,    // [n_unique_h * N]
    const double* inv_pi_sqrt_all,// [n_unique_h * N]
    const double* sym_all,        // [n_unique_h * N * N] optional symmetric similarity S_h for short-branch uniformization
    int32_t n_nodes,
    const int32_t* parent,        // [n_nodes], parent[0] == -1 (rerooted at node 0)
    const double* blen,           // [n_nodes], branch length from node u to parent[u]
    const int32_t* post_order,    // [n_nodes - 1] non-root nodes in bottom-up order
    const int32_t* node_to_leaf,  // [n_nodes], leaf index in 0..n_leaves-1 or -1 for internal nodes
    int32_t n_leaves,
    int32_t n_cols,
    const int32_t* leaf_codons,   // [n_leaves * n_cols], state in 0..N-1 or -1 if missing/stop
    const int32_t* col_h_idx,     // [n_cols], index in 0..n_unique_h-1
    int32_t n_rates,
    const double* rate_scales,    // [n_rates]
    const double* rate_weights,   // [n_rates]
    double* out_col_log2_ll       // [n_cols]
) {
    if (N <= 0 || n_unique_h <= 0 || n_nodes <= 0 || n_leaves <= 0 || n_cols <= 0 || n_rates <= 0) {
        return;
    }
    const size_t Nu = static_cast<size_t>(N);
    const size_t NN = Nu * Nu;
    // Transpose evecs_all once for cache-friendly reads: V_T[m, k, b] = evecs_all[m, b, k]
    std::vector<double> vt_all(static_cast<size_t>(n_unique_h) * NN);
    for (int m = 0; m < n_unique_h; ++m) {
        const double* V = evecs_all + static_cast<size_t>(m) * NN;
        double* VT = vt_all.data() + static_cast<size_t>(m) * NN;
        for (int row = 0; row < N; ++row) {
            for (int col = 0; col < N; ++col) {
                VT[static_cast<size_t>(col) * Nu + row] = V[static_cast<size_t>(row) * Nu + col];
            }
        }
    }

    // Lazily precompute sparse CSR subtraction-free uniformization matrices P_unif = I + Q / alpha
    // ONLY when sym_all is provided AND at least one active branch has rho * t * ||Q||_inf < 0.05.
    // Codon CTMC generators have <= 10 nonzeros per row (single-nt neighbors + diagonal), so CSR
    // matvec is ~6x faster than dense N x N matvec on short branches.
    double min_eff_t = 1e300;
    for (int r = 0; r < n_rates; ++r) {
        if (rate_weights[r] <= 0.0) continue;
        double rho = rate_scales[r];
        for (int idx = 0; idx < n_nodes - 1; ++idx) {
            double te = rho * blen[post_order[idx]];
            if (te < min_eff_t) min_eff_t = te;
        }
    }
    struct SparseRowMat {
        std::vector<int32_t> row_ptr;
        std::vector<int32_t> col_idx;
        std::vector<double> vals;
    };
    std::vector<SparseRowMat> p_unif_csr;
    std::vector<double> alpha_all(static_cast<size_t>(n_unique_h), 0.0);
    bool any_short_branch = false;
    if (sym_all != nullptr && min_eff_t < 1e290) {
        // First check max diagonal rate per flank cheaply in O(M * N)
        std::vector<double> max_diag_h(static_cast<size_t>(n_unique_h), 0.0);
        for (int m = 0; m < n_unique_h; ++m) {
            const double* S = sym_all + static_cast<size_t>(m) * NN;
            double md = 0.0;
            for (int i = 0; i < N; ++i) {
                double d = -S[static_cast<size_t>(i) * Nu + i];
                if (d > md) md = d;
            }
            max_diag_h[m] = md;
            if (md > 0.0 && md * min_eff_t < 0.05) any_short_branch = true;
        }
        if (any_short_branch) {
            p_unif_csr.resize(static_cast<size_t>(n_unique_h));
            std::vector<double> row_sums(Nu, 0.0);
            for (int m = 0; m < n_unique_h; ++m) {
                if (max_diag_h[m] <= 0.0 || max_diag_h[m] * min_eff_t >= 0.05) continue;
                const double* S = sym_all + static_cast<size_t>(m) * NN;
                const double* psq = pi_sqrt_all + static_cast<size_t>(m) * Nu;
                const double* ipsq = inv_pi_sqrt_all + static_cast<size_t>(m) * Nu;
                double max_diag = 0.0;
                for (int i = 0; i < N; ++i) {
                    double rs = 0.0;
                    const double* S_i = S + static_cast<size_t>(i) * Nu;
                    const double ipsq_i = ipsq[i];
                    for (int j = 0; j < N; ++j) {
                        if (i == j) continue;
                        double s_ij = S_i[j];
                        if (s_ij > 0.0) {
                            rs += ipsq_i * s_ij * psq[j];
                        }
                    }
                    row_sums[i] = rs;
                    if (rs > max_diag) max_diag = rs;
                }
                if (max_diag > 0.0) {
                    double alpha = max_diag * 1.000001;
                    double inv_a = 1.0 / alpha;
                    alpha_all[m] = alpha;
                    SparseRowMat& csr = p_unif_csr[m];
                    csr.row_ptr.resize(Nu + 1, 0);
                    csr.col_idx.reserve(Nu * 12);
                    csr.vals.reserve(Nu * 12);
                    for (int i = 0; i < N; ++i) {
                        csr.row_ptr[i] = static_cast<int32_t>(csr.col_idx.size());
                        const double* S_i = S + static_cast<size_t>(i) * Nu;
                        const double ipsq_i = ipsq[i];
                        for (int j = 0; j < N; ++j) {
                            if (i == j) {
                                double dval = std::max(0.0, 1.0 - row_sums[i] * inv_a);
                                if (dval > 0.0) {
                                    csr.col_idx.push_back(j);
                                    csr.vals.push_back(dval);
                                }
                            } else {
                                double s_ij = S_i[j];
                                if (s_ij > 0.0) {
                                    double pval = (ipsq_i * s_ij * psq[j]) * inv_a;
                                    if (pval > 0.0) {
                                        csr.col_idx.push_back(j);
                                        csr.vals.push_back(pval);
                                    }
                                }
                            }
                        }
                    }
                    csr.row_ptr[N] = static_cast<int32_t>(csr.col_idx.size());
                }
            }
        }
    }

    std::vector<double> L_node(static_cast<size_t>(n_nodes) * Nu, 0.0);
    std::vector<double> node_scale_log2(static_cast<size_t>(n_nodes), 0.0);
    std::vector<double> tmp_proj(Nu, 0.0);
    std::vector<double> weighted_L(Nu, 0.0);
    std::vector<double> v_cur(Nu, 0.0);
    std::vector<double> v_nxt(Nu, 0.0);
    std::vector<double> msg_buf(Nu, 0.0);
    std::vector<double> mix_log2(static_cast<size_t>(n_rates), -1e9);

    // Precompute exp_table[r * (n_unique_h * n_nodes * N) + h * (n_nodes * N) + u * N + k]
    std::vector<double> exp_table(static_cast<size_t>(n_rates) * n_unique_h * n_nodes * Nu, 1.0);
    for (int r = 0; r < n_rates; ++r) {
        if (rate_weights[r] <= 0.0) continue;
        double rho = rate_scales[r];
        size_t r_off = static_cast<size_t>(r) * n_unique_h * n_nodes * Nu;
        for (int h = 0; h < n_unique_h; ++h) {
            const double* evals = evals_all + static_cast<size_t>(h) * Nu;
            size_t h_off = r_off + static_cast<size_t>(h) * n_nodes * Nu;
            for (int idx = 0; idx < n_nodes - 1; ++idx) {
                int u = post_order[idx];
                double t = rho * blen[u];
                double* et = exp_table.data() + h_off + static_cast<size_t>(u) * Nu;
                for (int k = 0; k < N; ++k) {
                    et[k] = std::exp(evals[k] * t);
                }
            }
        }
    }

    const int ref_leaf = node_to_leaf[0];
    if (ref_leaf < 0 || ref_leaf >= n_leaves) {
        for (int col = 0; col < n_cols; ++col) out_col_log2_ll[col] = 0.0;
        return;
    }

    for (int col = 0; col < n_cols; ++col) {
        int ref_st = leaf_codons[static_cast<size_t>(ref_leaf) * n_cols + col];
        if (ref_st < 0 || ref_st >= N) {
            out_col_log2_ll[col] = 0.0;
            continue;
        }
        int h = col_h_idx[col];
        if (h < 0 || h >= n_unique_h) {
            out_col_log2_ll[col] = 0.0;
            continue;
        }
        const double* V = evecs_all + static_cast<size_t>(h) * NN;
        const double* VT = vt_all.data() + static_cast<size_t>(h) * NN;
        const double* pi_sq = pi_sqrt_all + static_cast<size_t>(h) * Nu;
        const double* inv_pi_sq = inv_pi_sqrt_all + static_cast<size_t>(h) * Nu;
        const double* V_ref = V + static_cast<size_t>(ref_st) * Nu;
        const double inv_pi_ref = inv_pi_sq[ref_st];
        const double alpha_h = (sym_all != nullptr) ? alpha_all[h] : 0.0;
        const SparseRowMat* Pu_csr = (alpha_h > 0.0 && !p_unif_csr.empty() && !p_unif_csr[h].row_ptr.empty())
            ? &p_unif_csr[h] : nullptr;

        for (int r = 0; r < n_rates; ++r) {
            if (rate_weights[r] <= 0.0) {
                mix_log2[r] = -1e9;
                continue;
            }
            const double rho = rate_scales[r];
            const double* exp_h = exp_table.data() + (static_cast<size_t>(r) * n_unique_h + h) * n_nodes * Nu;
            std::fill(node_scale_log2.begin(), node_scale_log2.end(), 0.0);
            for (int u = 0; u < n_nodes; ++u) {
                if (node_to_leaf[u] < 0) {
                    std::fill(L_node.data() + static_cast<size_t>(u) * Nu, L_node.data() + static_cast<size_t>(u + 1) * Nu, 1.0);
                }
            }

            // Bottom-up conditional pruning over post_order[0 .. n_nodes - 2]
            for (int idx = 0; idx < n_nodes - 1; ++idx) {
                int u = post_order[idx];
                int p = parent[u];
                if (p < 0) continue;
                int lf = node_to_leaf[u];
                int leaf_st = -1;
                if (lf >= 0) {
                    leaf_st = leaf_codons[static_cast<size_t>(lf) * n_cols + col];
                    if (leaf_st < 0 || leaf_st >= N) {
                        continue;
                    }
                }

                const double t_eff = rho * blen[u];
                const double lam = alpha_h * t_eff;
                const bool use_unif = (Pu_csr != nullptr && lam < 0.05);

                if (use_unif) {
                    // Sparse CSR subtraction-free uniformization: msg = exp(-lam) * sum_{k>=0} (lam^k / k!) P_unif^k v_0
                    const int32_t* rp = Pu_csr->row_ptr.data();
                    const int32_t* ci = Pu_csr->col_idx.data();
                    const double* pv = Pu_csr->vals.data();
                    if (lf >= 0) {
                        std::fill(v_cur.begin(), v_cur.end(), 0.0);
                        v_cur[leaf_st] = 1.0;
                    } else {
                        const double* Lu = L_node.data() + static_cast<size_t>(u) * Nu;
                        std::copy(Lu, Lu + N, v_cur.begin());
                    }
                    double w_k = std::exp(-lam);
                    double msg_ref = 0.0;
                    if (p == 0) {
                        msg_ref = w_k * v_cur[ref_st];
                    } else {
                        for (int a = 0; a < N; ++a) msg_buf[a] = w_k * v_cur[a];
                    }
                    // Ensure k >= 6 so all 1-, 2-, and 3-nt codon transitions reach full relative precision
                    for (int k = 1; k <= 32; ++k) {
                        w_k *= lam / static_cast<double>(k);
                        double max_vn = 0.0;
                        for (int a = 0; a < N; ++a) {
                            double acc = 0.0;
                            const int32_t end_a = rp[a + 1];
                            for (int32_t e = rp[a]; e < end_a; ++e) {
                                acc += pv[e] * v_cur[ci[e]];
                            }
                            v_nxt[a] = acc;
                            if (acc > max_vn) max_vn = acc;
                        }
                        v_cur.swap(v_nxt);
                        if (p == 0) {
                            double term = w_k * v_cur[ref_st];
                            msg_ref += term;
                            if (k >= 6 && w_k * max_vn <= 1e-16 * std::max(msg_ref, 1e-300)) break;
                        } else {
                            double max_m_acc = 0.0;
                            for (int a = 0; a < N; ++a) {
                                msg_buf[a] += w_k * v_cur[a];
                                if (msg_buf[a] > max_m_acc) max_m_acc = msg_buf[a];
                            }
                            if (k >= 6 && w_k * max_vn <= 1e-16 * std::max(max_m_acc, 1e-300)) break;
                        }
                    }

                    if (p == 0) {
                        double val = std::max(1e-300, msg_ref);
                        node_scale_log2[0] += std::log2(val) + node_scale_log2[u];
                    } else {
                        double* Lp = L_node.data() + static_cast<size_t>(p) * Nu;
                        double max_m = 0.0;
                        for (int a = 0; a < N; ++a) {
                            Lp[a] *= msg_buf[a];
                            if (Lp[a] > max_m) max_m = Lp[a];
                        }
                        node_scale_log2[p] += node_scale_log2[u];
                        if (max_m > 0.0 && (max_m < 1e-80 || max_m > 1e80)) {
                            double inv_m = 1.0 / max_m;
                            for (int a = 0; a < N; ++a) Lp[a] *= inv_m;
                            node_scale_log2[p] += std::log2(max_m);
                        }
                    }
                    continue;
                }

                const double* et_u = exp_h + static_cast<size_t>(u) * Nu;
                if (lf >= 0) {
                    double psq_st = pi_sq[leaf_st];
                    for (int k = 0; k < N; ++k) {
                        tmp_proj[k] = psq_st * VT[static_cast<size_t>(k) * Nu + leaf_st] * et_u[k];
                    }
                } else {
                    const double* Lu = L_node.data() + static_cast<size_t>(u) * Nu;
                    for (int b = 0; b < N; ++b) weighted_L[b] = pi_sq[b] * Lu[b];
                    for (int k = 0; k < N; ++k) {
                        const double* VT_k = VT + static_cast<size_t>(k) * Nu;
                        double s = 0.0;
                        for (int b = 0; b < N; ++b) s += VT_k[b] * weighted_L[b];
                        tmp_proj[k] = s * et_u[k];
                    }
                }

                if (p == 0) {
                    double acc = 0.0;
                    for (int k = 0; k < N; ++k) acc += V_ref[k] * tmp_proj[k];
                    double val = std::max(1e-300, acc * inv_pi_ref);
                    node_scale_log2[0] += std::log2(val) + node_scale_log2[u];
                } else {
                    double* Lp = L_node.data() + static_cast<size_t>(p) * Nu;
                    double max_m = 0.0;
                    for (int a = 0; a < N; ++a) {
                        const double* V_a = V + static_cast<size_t>(a) * Nu;
                        double acc = 0.0;
                        for (int k = 0; k < N; ++k) acc += V_a[k] * tmp_proj[k];
                        double m = std::max(0.0, acc * inv_pi_sq[a]);
                        Lp[a] *= m;
                        if (Lp[a] > max_m) max_m = Lp[a];
                    }
                    node_scale_log2[p] += node_scale_log2[u];
                    if (max_m > 0.0 && (max_m < 1e-80 || max_m > 1e80)) {
                        double inv_m = 1.0 / max_m;
                        for (int a = 0; a < N; ++a) Lp[a] *= inv_m;
                        node_scale_log2[p] += std::log2(max_m);
                    }
                }
            }
            mix_log2[r] = node_scale_log2[0];
        }

        if (n_rates == 1) {
            out_col_log2_ll[col] = mix_log2[0];
        } else {
            double max_l2 = -1e9;
            for (int r = 0; r < n_rates; ++r) {
                if (rate_weights[r] > 0.0) {
                    double v = mix_log2[r] + std::log2(rate_weights[r]);
                    if (v > max_l2) max_l2 = v;
                }
            }
            if (max_l2 <= -5e8) {
                out_col_log2_ll[col] = -1e9;
            } else {
                double sum_exp = 0.0;
                for (int r = 0; r < n_rates; ++r) {
                    if (rate_weights[r] > 0.0) {
                        double v = mix_log2[r] + std::log2(rate_weights[r]);
                        sum_exp += std::exp2(v - max_l2);
                    }
                }
                out_col_log2_ll[col] = max_l2 + std::log2(std::max(1e-300, sum_exp));
            }
        }
    }
}

void ctmc_rerooted_cond_loglik(
    int32_t N,
    int32_t n_unique_h,
    const double* evals_all,
    const double* evecs_all,
    const double* pi_sqrt_all,
    const double* inv_pi_sqrt_all,
    int32_t n_nodes,
    const int32_t* parent,
    const double* blen,
    const int32_t* post_order,
    const int32_t* node_to_leaf,
    int32_t n_leaves,
    int32_t n_cols,
    const int32_t* leaf_codons,
    const int32_t* col_h_idx,
    int32_t n_rates,
    const double* rate_scales,
    const double* rate_weights,
    double* out_col_log2_ll
) {
    ctmc_rerooted_cond_loglik_unif(
        N, n_unique_h, evals_all, evecs_all, pi_sqrt_all, inv_pi_sqrt_all, nullptr,
        n_nodes, parent, blen, post_order, node_to_leaf, n_leaves, n_cols,
        leaf_codons, col_h_idx, n_rates, rate_scales, rate_weights, out_col_log2_ll
    );
}



// Fast transcript profiler for 100-way vertebrate (or aligned multi-species) scan.
// seq_codons_flat: int32[n_sp * n_cod], row 0 is reference (hg38), -1 for gap/N.
// sp_weights: double[n_sp], GSC/branch phylogenetic weights (row 0 = 0 or excluded).
// pair_stop_all[5 * 64 * 64], is_4d[64], nsr_4d_all[5 * 64 * 64]
// Outputs per codon t (length n_cod):
//   out_w_obs_4d[5 * n_cod]: weighted matching non-stop-risk 4D observations in frame f
//   out_w_tot_4d[5 * n_cod]: weighted total non-stop-risk 4D observations in frame f
//   out_w_obs_all4d[n_cod]: weighted matching all-4D observations
//   out_w_tot_all4d[n_cod]: weighted total all-4D observations
//   out_w_stop_frac[5 * n_cod]: weighted stop density at codon t across covered species
void profile_alignment_5frame(
    int32_t n_sp,
    int32_t n_cod,
    const int32_t* seq_codons_flat,
    const double* sp_weights,
    const uint8_t* pair_stop_all,
    const uint8_t* single_m0,
    const uint8_t* is_4d,
    const uint8_t* nsr_4d_all,
    double* out_w_obs_4d,
    double* out_w_tot_4d,
    double* out_w_obs_all4d,
    double* out_w_tot_all4d,
    double* out_w_stop_rate,
    double* out_w_stop_cov
) {
    if (n_sp <= 0 || n_cod <= 0) return;
    const size_t n_cod_sz = static_cast<size_t>(n_cod);
    std::fill(out_w_obs_4d, out_w_obs_4d + static_cast<size_t>(5) * n_cod_sz, 0.0);
    std::fill(out_w_tot_4d, out_w_tot_4d + static_cast<size_t>(5) * n_cod_sz, 0.0);
    std::fill(out_w_obs_all4d, out_w_obs_all4d + n_cod_sz, 0.0);
    std::fill(out_w_tot_all4d, out_w_tot_all4d + n_cod_sz, 0.0);
    std::fill(out_w_stop_rate, out_w_stop_rate + static_cast<size_t>(5) * n_cod_sz, 0.0);
    std::fill(out_w_stop_cov, out_w_stop_cov + static_cast<size_t>(5) * n_cod_sz, 0.0);

    const int32_t* ref = seq_codons_flat;
    for (int32_t s = 1; s < n_sp; ++s) {
        double w = sp_weights[s];
        if (w <= 0.0) continue;
        const int32_t* row = seq_codons_flat + static_cast<size_t>(s) * n_cod_sz;
        for (int32_t t = 0; t < n_cod; ++t) {
            const size_t t_sz = static_cast<size_t>(t);
            int cr = ref[t_sz];
            int cs = row[t_sz];
            if (cr >= 0 && cr < 64 && cs >= 0 && cs < 64) {
                if (is_4d[cr] && ((cr >> 2) == (cs >> 2))) {
                    int match = ((cr & 3) == (cs & 3)) ? 1 : 0;
                    out_w_tot_all4d[t_sz] += w;
                    if (match) out_w_obs_all4d[t_sz] += w;
                    if (t + 1 < n_cod) {
                        int cr_n = ref[t_sz + 1];
                        int cs_n = row[t_sz + 1];
                        if (cr_n >= 0 && cr_n < 64 && cs_n >= 0 && cs_n < 64) {
                            for (int f = 0; f < 5; ++f) {
                                int idx_r = (f << 12) | (cr << 6) | cr_n;
                                int idx_s = (f << 12) | (cs << 6) | cs_n;
                                if (nsr_4d_all[idx_r] && nsr_4d_all[idx_s]) {
                                    const size_t ft = static_cast<size_t>(f) * n_cod_sz + t_sz;
                                    out_w_tot_4d[ft] += w;
                                    if (match) out_w_obs_4d[ft] += w;
                                }
                            }
                        }
                    }
                }
            }
            if (cs >= 0 && cs < 64) {
                if (t + 1 < n_cod && row[t_sz + 1] >= 0 && row[t_sz + 1] < 64) {
                    int csn = row[t_sz + 1];
                    for (int f = 0; f < 5; ++f) {
                        const size_t ft = static_cast<size_t>(f) * n_cod_sz + t_sz;
                        out_w_stop_cov[ft] += w;
                        if (pair_stop_all[(f << 12) | (cs << 6) | csn]) {
                            out_w_stop_rate[ft] += w;
                        }
                    }
                } else {
                    // Terminal codon for Frame -0 (f=2)
                    const size_t ft2 = static_cast<size_t>(2) * n_cod_sz + t_sz;
                    out_w_stop_cov[ft2] += w;
                    if (single_m0[cs]) {
                        out_w_stop_rate[ft2] += w;
                    }
                }
            }
        }
    }
}

// Exact O(L) MDL-Kadane optimal segment extraction with stop-tolerance penalty.
// Given per-codon score[t] and stop_penalty[t] (>= 0), finds up to max_segs
// disjoint intervals [start, end) (length >= min_len) with net gain > min_gain.
// Returns number of segments written to out_starts / out_ends / out_scores.
int32_t kadane_mdl_segments(
    int32_t n_cod,
    const double* scores,
    int32_t min_len,
    double init_penalty,
    int32_t max_segs,
    int32_t* out_starts,
    int32_t* out_ends,
    double* out_scores
) {
    if (n_cod <= 0 || min_len <= 0 || max_segs <= 0 || n_cod < min_len) return 0;
    std::vector<double> avail(scores, scores + n_cod);
    std::vector<uint8_t> masked(n_cod, 0);
    int32_t found = 0;

    while (found < max_segs) {
        double best_sum = 0.0;
        int32_t best_s = -1, best_e = -1;

        int32_t t = 0;
        while (t < n_cod) {
            if (masked[t]) {
                t++;
                continue;
            }
            int32_t run_start = t;
            while (t < n_cod && !masked[t]) t++;
            int32_t run_len = t - run_start;
            if (run_len < min_len) continue;

            std::vector<double> pref(run_len + 1, 0.0);
            for (int32_t i = 0; i < run_len; ++i) {
                pref[i + 1] = pref[i] + avail[run_start + i];
            }
            double min_pref = 0.0;
            int32_t min_idx = 0;
            for (int32_t e = min_len; e <= run_len; ++e) {
                int32_t s_cand = e - min_len;
                if (pref[s_cand] < min_pref) {
                    min_pref = pref[s_cand];
                    min_idx = s_cand;
                }
                double val = pref[e] - min_pref;
                if (val > best_sum) {
                    best_sum = val;
                    best_s = run_start + min_idx;
                    best_e = run_start + e;
                }
            }
        }
        if (best_s < 0 || best_sum <= init_penalty) break;
        out_starts[found] = best_s;
        out_ends[found] = best_e;
        out_scores[found] = best_sum - init_penalty;
        found++;
        for (int32_t k = best_s; k < best_e; ++k) masked[k] = 1;
    }
    return found;
}

} // extern "C"
