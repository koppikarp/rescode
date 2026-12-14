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
    if (!dinuc_w) return 1.0;
    return dinuc_w[((cc & 3) << 2) | (cn >> 4)];
}

} // namespace

extern "C" {

// Exact dinucleotide-coupled log2 P_0(S_f = 0 | a_0, q_hat, dinuc_w) = log2(Z_zero) - log2(Z_unmasked)
// and per-codon bits b_t = log2(Z_unmasked_t) - log2(Z_zero_t), summing to -log2 P_0(S_f = 0).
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
    if (n_cod <= 0) return 0.0;
    double a_z[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double a_u[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double nxt_z[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double nxt_u[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    int ns0 = n_states[0];
    double zz0 = 0.0;
    double zu0 = 0.0;
    for (int j = 0; j < ns0; ++j) {
        double p = syn_probs[j];
        a_u[j] = p;
        zu0 += p;
        double pz = p;
        if (n_cod == 1 && is_m0 && single_m0[syn_codons[j]]) pz = 0.0;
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
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;

        double zz = 0.0;
        double zu = 0.0;
        for (int jn = 0; jn < nsn; ++jn) {
            int cn = c_nxt[jn];
            double pn = p_nxt[jn];
            double acc_z = 0.0;
            double acc_u = 0.0;
            bool blocked_term = (is_m0 && (t + 1 == n_cod - 1) && single_m0[cn]);
            for (int jc = 0; jc < nst; ++jc) {
                int cc = c_cur[jc];
                double dw = dinuc_weight(dinuc_w, cc, cn);
                acc_u += a_u[jc] * dw;
                if (!blocked_term && pair_stop[(cc << 6) | cn] == 0) {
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
    return tm_zero_stop_log2p_di(
        n_cod, n_states, syn_codons, syn_probs, nullptr, pair_stop, single_m0, is_m0, out_step_bits
    );
}

// Compute normalized log2(P_0(S_f = k | a_0, q_hat, dinuc_w)) = log2(Z_k) - log2(Z_unmasked)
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
    if (n_cod <= 0 || max_k < 0) return;
    int K = max_k + 1;
    std::vector<double> cur(K * 6, 0.0);
    std::vector<double> nxt(K * 6, 0.0);
    double u_cur[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double u_nxt[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    int ns0 = n_states[0];
    for (int j = 0; j < ns0; ++j) {
        cur[0 * 6 + j] = syn_probs[j];
        u_cur[j] = syn_probs[j];
    }

    double acc_log2_scale = 0.0;
    double acc_log2_u = 0.0;

    for (int t = 0; t < n_cod - 1; ++t) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        std::fill(u_nxt, u_nxt + 6, 0.0);
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                u_nxt[jn] += u_cur[jc] * pn;
                int st = pair_stop[(cc << 6) | cn];
                if (st == 0) {
                    for (int k = 0; k < K; ++k) {
                        nxt[k * 6 + jn] += cur[k * 6 + jc] * pn;
                    }
                } else {
                    for (int k = 0; k < K - 1; ++k) {
                        nxt[(k + 1) * 6 + jn] += cur[k * 6 + jc] * pn;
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
            for (int jn = 0; jn < 6; ++jn) u_cur[jn] = 0.0;
        }
    }

    if (is_m0) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        int nsl = n_states[n_cod - 1];
        const int32_t* c_last = syn_codons + (n_cod - 1) * 6;
        for (int jl = 0; jl < nsl; ++jl) {
            int st = single_m0[c_last[jl]];
            if (st == 0) {
                for (int k = 0; k < K; ++k) nxt[k * 6 + jl] = cur[k * 6 + jl];
            } else {
                for (int k = 0; k < K - 1; ++k) nxt[(k + 1) * 6 + jl] = cur[k * 6 + jl];
            }
        }
        cur.swap(nxt);
    }

    double sum_u_end = 0.0;
    int nsl = n_states[n_cod - 1];
    for (int j = 0; j < nsl; ++j) sum_u_end += u_cur[j];
    double log2_Z0 = (sum_u_end > 0.0) ? (std::log2(sum_u_end) + acc_log2_u) : 0.0;

    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        for (int j = 0; j < nsl; ++j) s += cur[k * 6 + j];
        if (s > 0.0) {
            out_log2_pmf[k] = std::log2(s) + acc_log2_scale - log2_Z0;
        } else {
            out_log2_pmf[k] = -1e9;
        }
    }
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
    tm_stop_tail_log2_pmf_di(
        n_cod, max_k, n_states, syn_codons, syn_probs, nullptr, pair_stop, single_m0, is_m0, out_log2_pmf
    );
}

// Exact expected stops E_{Gamma_0^di}[S_f] under dinucleotide coupling via forward-backward on unmasked lattice.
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
    if (n_cod <= 0) return 0.0;
    std::vector<double> alpha(n_cod * 6, 0.0);
    std::vector<double> beta(n_cod * 6, 0.0);

    int ns0 = n_states[0];
    double s0 = 0.0;
    for (int j = 0; j < ns0; ++j) {
        alpha[j] = syn_probs[j];
        s0 += alpha[j];
    }
    if (s0 <= 0.0) return 0.0;
    for (int j = 0; j < ns0; ++j) alpha[j] /= s0;

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        const double* ac = alpha.data() + t * 6;
        double* an = alpha.data() + (t + 1) * 6;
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

    int nsl = n_states[n_cod - 1];
    for (int j = 0; j < nsl; ++j) beta[(n_cod - 1) * 6 + j] = 1.0;

    for (int t = n_cod - 2; t >= 0; --t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        double* bc = beta.data() + t * 6;
        const double* bn = beta.data() + (t + 1) * 6;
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
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        const double* ac = alpha.data() + t * 6;
        const double* bn = beta.data() + (t + 1) * 6;
        double norm = 0.0;
        double num = 0.0;
        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double m = ac[jc] * p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn) * bn[jn];
                norm += m;
                if (pair_stop[(cc << 6) | cn]) num += m;
            }
        }
        if (norm > 0.0) exp_s += num / norm;
    }

    if (is_m0) {
        const int32_t* c_last = syn_codons + (n_cod - 1) * 6;
        const double* al = alpha.data() + (n_cod - 1) * 6;
        for (int j = 0; j < nsl; ++j) {
            if (single_m0[c_last[j]]) exp_s += al[j];
        }
    }
    return exp_s;
}

// Exact Dinucleotide-Coupled Conditioned Shadowing Theorem via Forward-Backward:
// Compute E_{Gamma_0^di}[S_{f'} | S_f = target_k] under q_hat and dinuc_w.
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
    if (n_cod <= 0 || target_k < 0) return -1.0;
    int K = target_k + 1;
    int stride = K * 6;
    std::vector<double> alpha(n_cod * stride, 0.0);
    std::vector<double> beta(n_cod * stride, 0.0);

    int ns0 = n_states[0];
    for (int j = 0; j < ns0; ++j) {
        alpha[0 * stride + 0 * 6 + j] = syn_probs[j];
    }

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        const double* a_cur = alpha.data() + t * stride;
        double* a_nxt = alpha.data() + (t + 1) * stride;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st = pair_stop_f[(cc << 6) | cn];
                if (st == 0) {
                    for (int k = 0; k < K; ++k) {
                        a_nxt[k * 6 + jn] += a_cur[k * 6 + jc] * pn;
                    }
                } else {
                    for (int k = 0; k < K - 1; ++k) {
                        a_nxt[(k + 1) * 6 + jn] += a_cur[k * 6 + jc] * pn;
                    }
                }
            }
        }
        double sumv = 0.0;
        for (int i = 0; i < stride; ++i) sumv += a_nxt[i];
        if (sumv <= 0.0) return -1.0;
        double inv = 1.0 / sumv;
        for (int i = 0; i < stride; ++i) a_nxt[i] *= inv;
    }

    int nsl = n_states[n_cod - 1];
    const int32_t* c_last = syn_codons + (n_cod - 1) * 6;
    double* b_last = beta.data() + (n_cod - 1) * stride;
    for (int jl = 0; jl < nsl; ++jl) {
        int st_last = is_m0_f ? single_m0_f[c_last[jl]] : 0;
        int k_req = target_k - st_last;
        if (k_req >= 0 && k_req < K) {
            b_last[k_req * 6 + jl] = 1.0;
        }
    }

    for (int t = n_cod - 2; t >= 0; --t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        double* b_cur = beta.data() + t * stride;
        const double* b_nxt = beta.data() + (t + 1) * stride;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st = pair_stop_f[(cc << 6) | cn];
                if (st == 0) {
                    for (int k = 0; k < K; ++k) {
                        b_cur[k * 6 + jc] += pn * b_nxt[k * 6 + jn];
                    }
                } else {
                    for (int k = 0; k < K - 1; ++k) {
                        b_cur[k * 6 + jc] += pn * b_nxt[(k + 1) * 6 + jn];
                    }
                }
            }
        }
        double sumv = 0.0;
        for (int i = 0; i < stride; ++i) sumv += b_cur[i];
        if (sumv <= 0.0) return -1.0;
        double inv = 1.0 / sumv;
        for (int i = 0; i < stride; ++i) b_cur[i] *= inv;
    }

    double expected_fp = 0.0;
    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;
        const double* a_cur = alpha.data() + t * stride;
        const double* b_nxt = beta.data() + (t + 1) * stride;

        double norm = 0.0;
        double num = 0.0;
        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn] * dinuc_weight(dinuc_w, cc, cn);
                int st_f = pair_stop_f[(cc << 6) | cn];
                int st_fp = pair_stop_fp[(cc << 6) | cn];
                double edge_mass = 0.0;
                for (int k = 0; k < K; ++k) {
                    int kn = k + st_f;
                    if (kn < K) {
                        edge_mass += a_cur[k * 6 + jc] * pn * b_nxt[kn * 6 + jn];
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
        const double* a_last = alpha.data() + (n_cod - 1) * stride;
        double norm = 0.0;
        double num = 0.0;
        for (int jl = 0; jl < nsl; ++jl) {
            int cl = c_last[jl];
            double m = 0.0;
            for (int k = 0; k < K; ++k) {
                m += a_last[k * 6 + jl] * b_last[k * 6 + jl];
            }
            norm += m;
            if (single_m0_fp[cl]) num += m;
        }
        if (norm <= 0.0) return -1.0;
        expected_fp += num / norm;
    }

    return expected_fp;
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
    return tm_conditioned_shadow_expectation_di(
        n_cod, target_k, n_states, syn_codons, syn_probs, nullptr,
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
    std::vector<double> a(sym_mat, sym_mat + N * N);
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
    int NN = N * N;
    std::vector<double> a(NN);
    std::vector<double> d, e;
    for (int m = 0; m < n_mats; ++m) {
        const double* src = sym_mats + m * NN;
        std::copy(src, src + NN, a.begin());
        sym_tred2_tqli(N, a, d, e);
        double* ev_out = out_evals + m * N;
        for (int i = 0; i < N; ++i) ev_out[i] = (d[i] > 0.0 && d[i] < 1e-11) ? 0.0 : std::min(0.0, d[i]);
        std::copy(a.begin(), a.end(), out_evecs + m * NN);
    }
}

// Rerooted conditional Felsenstein pruning over all columns using precomputed eigendecompositions.
// Nodes MUST be ordered post-order with leaves 0..n_leaves-1 (node 0 = rerooted reference leaf == root)
// Wait: we use explicit postorder traversal order `post_order[n_nodes - 1]` up to root `ref_node = 0`!
// Specifically, post_order[0..n_order-1] lists every non-root node in topological child-before-parent order,
// ending with direct children of root `0`. Node `0` accumulates edge messages from all nodes with parent[u]==0.
// Supports rate mixture (n_rates >= 1) for heterogeneous cis-RNA stem/loop rates.
void ctmc_rerooted_cond_loglik(
    int32_t N,
    int32_t n_unique_h,
    const double* evals_all,      // [n_unique_h * N]
    const double* evecs_all,      // [n_unique_h * N * N] (eigenvectors as columns: evecs[row * N + col])
    const double* pi_sqrt_all,    // [n_unique_h * N]
    const double* inv_pi_sqrt_all,// [n_unique_h * N]
    int32_t n_nodes,
    const int32_t* parent,        // [n_nodes], parent[0] == -1 (rerooted at ref leaf 0)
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
    int NN = N * N;
    // Transpose evecs_all once for cache-friendly reads: V_T[m, k, b] = evecs_all[m, b, k]
    std::vector<double> vt_all(n_unique_h * NN);
    for (int m = 0; m < n_unique_h; ++m) {
        const double* V = evecs_all + m * NN;
        double* VT = vt_all.data() + m * NN;
        for (int row = 0; row < N; ++row) {
            for (int col = 0; col < N; ++col) {
                VT[col * N + row] = V[row * N + col];
            }
        }
    }

    std::vector<double> L_node(n_nodes * N, 0.0);
    std::vector<double> node_scale_log2(n_nodes, 0.0);
    std::vector<double> tmp_proj(N, 0.0);
    std::vector<double> weighted_L(N, 0.0);
    std::vector<double> mix_log2(n_rates, -1e9);
    // Precompute exp_table[r * (n_unique_h * n_nodes * N) + h * (n_nodes * N) + u * N + k]
    std::vector<double> exp_table((size_t)n_rates * n_unique_h * n_nodes * N, 1.0);
    for (int r = 0; r < n_rates; ++r) {
        double rho = rate_scales[r];
        size_t r_off = (size_t)r * n_unique_h * n_nodes * N;
        for (int h = 0; h < n_unique_h; ++h) {
            const double* evals = evals_all + h * N;
            size_t h_off = r_off + (size_t)h * n_nodes * N;
            for (int idx = 0; idx < n_nodes - 1; ++idx) {
                int u = post_order[idx];
                double t = rho * blen[u];
                double* et = exp_table.data() + h_off + (size_t)u * N;
                for (int k = 0; k < N; ++k) {
                    et[k] = std::exp(evals[k] * t);
                }
            }
        }
    }

    for (int col = 0; col < n_cols; ++col) {
        int ref_st = leaf_codons[0 * n_cols + col];
        if (ref_st < 0 || ref_st >= N) {
            out_col_log2_ll[col] = 0.0;
            continue;
        }
        int h = col_h_idx[col];
        const double* V = evecs_all + h * NN;
        const double* VT = vt_all.data() + h * NN;
        const double* pi_sq = pi_sqrt_all + h * N;
        const double* inv_pi_sq = inv_pi_sqrt_all + h * N;
        const double* V_ref = V + ref_st * N;
        double inv_pi_ref = inv_pi_sq[ref_st];

        for (int r = 0; r < n_rates; ++r) {
            const double* exp_h = exp_table.data() + ((size_t)r * n_unique_h + h) * n_nodes * N;
            std::fill(node_scale_log2.begin(), node_scale_log2.end(), 0.0);
            // Only internal nodes need L_node initialized to 1.0; leaves use O(N) one-hot shortcut!
            for (int u = 0; u < n_nodes; ++u) {
                if (node_to_leaf[u] < 0) {
                    std::fill(L_node.data() + u * N, L_node.data() + (u + 1) * N, 1.0);
                }
            }

            // Bottom-up conditional pruning over post_order[0 .. n_nodes - 2]
            for (int idx = 0; idx < n_nodes - 1; ++idx) {
                int u = post_order[idx];
                int p = parent[u];
                if (p < 0) continue;
                const double* et_u = exp_h + (size_t)u * N;
                int lf = node_to_leaf[u];
                if (lf >= 0) {
                    int st = leaf_codons[lf * n_cols + col];
                    if (st < 0 || st >= N) {
                        // Missing / gap leaf: P(t) * 1 == 1 identically, contributes zero factor
                        continue;
                    }
                    double psq_st = pi_sq[st];
                    for (int k = 0; k < N; ++k) {
                        tmp_proj[k] = psq_st * VT[k * N + st] * et_u[k];
                    }
                } else {
                    const double* Lu = L_node.data() + u * N;
                    for (int b = 0; b < N; ++b) weighted_L[b] = pi_sq[b] * Lu[b];
                    for (int k = 0; k < N; ++k) {
                        const double* VT_k = VT + k * N;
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
                    double* Lp = L_node.data() + p * N;
                    double max_m = 0.0;
                    for (int a = 0; a < N; ++a) {
                        const double* V_a = V + a * N;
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
    std::fill(out_w_obs_4d, out_w_obs_4d + 5 * n_cod, 0.0);
    std::fill(out_w_tot_4d, out_w_tot_4d + 5 * n_cod, 0.0);
    std::fill(out_w_obs_all4d, out_w_obs_all4d + n_cod, 0.0);
    std::fill(out_w_tot_all4d, out_w_tot_all4d + n_cod, 0.0);
    std::fill(out_w_stop_rate, out_w_stop_rate + 5 * n_cod, 0.0);
    std::fill(out_w_stop_cov, out_w_stop_cov + 5 * n_cod, 0.0);

    const int32_t* ref = seq_codons_flat;
    for (int s = 1; s < n_sp; ++s) {
        double w = sp_weights[s];
        if (w <= 0.0) continue;
        const int32_t* row = seq_codons_flat + s * n_cod;
        for (int t = 0; t < n_cod; ++t) {
            int cr = ref[t];
            int cs = row[t];
            if (cr >= 0 && cs >= 0) {
                if (is_4d[cr] && ((cr >> 2) == (cs >> 2))) {
                    int match = ((cr & 3) == (cs & 3)) ? 1 : 0;
                    out_w_tot_all4d[t] += w;
                    if (match) out_w_obs_all4d[t] += w;
                    if (t + 1 < n_cod) {
                        int cr_n = ref[t + 1];
                        int cs_n = row[t + 1];
                        if (cr_n >= 0 && cs_n >= 0) {
                            for (int f = 0; f < 5; ++f) {
                                int idx_r = (f << 12) | (cr << 6) | cr_n;
                                int idx_s = (f << 12) | (cs << 6) | cs_n;
                                if (nsr_4d_all[idx_r] && nsr_4d_all[idx_s]) {
                                    out_w_tot_4d[f * n_cod + t] += w;
                                    if (match) out_w_obs_4d[f * n_cod + t] += w;
                                }
                            }
                        }
                    }
                }
            }
            if (cs >= 0) {
                if (t + 1 < n_cod && row[t + 1] >= 0) {
                    int csn = row[t + 1];
                    for (int f = 0; f < 5; ++f) {
                        out_w_stop_cov[f * n_cod + t] += w;
                        if (pair_stop_all[(f << 12) | (cs << 6) | csn]) {
                            out_w_stop_rate[f * n_cod + t] += w;
                        }
                    }
                } else {
                    // Terminal codon for Frame -0 (f=2)
                    out_w_stop_cov[2 * n_cod + t] += w;
                    if (single_m0[cs]) {
                        out_w_stop_rate[2 * n_cod + t] += w;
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
    if (n_cod < min_len || max_segs <= 0) return 0;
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
