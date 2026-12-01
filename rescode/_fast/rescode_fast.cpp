// Fast C++17 core for RESCODE:
// 1. Exact O(L) Transfer-Matrix Synonymous Stop-Null (zero-stop & full tail PMF)
// 2. Exact Forward-Backward Conditioned Shadowing Theorem E[S_{f'} | S_f = k]
// 3. Exact O(L) MDL-Kadane Optimal-Interval Segmentation
// 4. Fast alignment codon-level 4D / NSR-4D / stop-count profiler

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" {

// Compute exact log2 P_0(S_f = 0 | a_0, q_hat) and per-codon step surprise b_t = -log2 Z_t.
// n_cod: number of Frame-0 codons (>= 1)
// n_states[t]: number of synonymous codons at position t (1..6)
// syn_codons[t * 6 + j]: codon index in 0..63
// syn_probs[t * 6 + j]: normalized codon probability q_hat(c) within AA at t
// pair_stop[64 * 64]: uint8 indicator I_f(c1, c2)
// single_m0[64]: uint8 indicator for Frame -0 on c_{N-1}
// is_m0: 1 if frame is -0, else 0
// out_step_bits[n_cod]: -log2(Z_t) at each step t (sum = -log2 P_0(S_f = 0))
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
    if (n_cod <= 0) return 0.0;
    double alpha[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double nxt[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    int ns0 = n_states[0];
    double z0 = 0.0;
    for (int j = 0; j < ns0; ++j) {
        double p = syn_probs[j];
        if (n_cod == 1 && is_m0) {
            int c0 = syn_codons[j];
            if (single_m0[c0]) p = 0.0;
        }
        alpha[j] = p;
        z0 += p;
    }
    if (z0 <= 0.0) {
        if (out_step_bits) {
            for (int t = 0; t < n_cod; ++t) out_step_bits[t] = 1e6;
        }
        return -1e9;
    }
    double log2p = std::log2(z0);
    if (out_step_bits) out_step_bits[0] = -std::log2(z0);
    for (int j = 0; j < ns0; ++j) alpha[j] /= z0;

    for (int t = 0; t < n_cod - 1; ++t) {
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;

        double z = 0.0;
        for (int jn = 0; jn < nsn; ++jn) {
            int cn = c_nxt[jn];
            double pn = p_nxt[jn];
            if (is_m0 && (t + 1 == n_cod - 1) && single_m0[cn]) {
                nxt[jn] = 0.0;
                continue;
            }
            double acc = 0.0;
            for (int jc = 0; jc < nst; ++jc) {
                int cc = c_cur[jc];
                if (pair_stop[(cc << 6) | cn] == 0) {
                    acc += alpha[jc];
                }
            }
            double v = acc * pn;
            nxt[jn] = v;
            z += v;
        }
        if (z <= 0.0) {
            if (out_step_bits) {
                out_step_bits[t + 1] = 1e6;
                for (int r = t + 2; r < n_cod; ++r) out_step_bits[r] = 0.0;
            }
            return -1e9;
        }
        double bits = -std::log2(z);
        log2p -= bits;
        if (out_step_bits) out_step_bits[t + 1] = bits;
        for (int jn = 0; jn < nsn; ++jn) alpha[jn] = nxt[jn] / z;
    }
    return log2p;
}

// Compute exact log2(P_0(S_f = k)) for k = 0 .. max_k via renormalized DP.
// out_log2_pmf must have length (max_k + 1). Values with 0 probability get -1e9.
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
    if (n_cod <= 0 || max_k < 0) return;
    int K = max_k + 1;
    std::vector<double> cur(K * 6, 0.0);
    std::vector<double> nxt(K * 6, 0.0);

    int ns0 = n_states[0];
    for (int j = 0; j < ns0; ++j) {
        cur[0 * 6 + j] = syn_probs[j];
    }

    double acc_log2_scale = 0.0;

    for (int t = 0; t < n_cod - 1; ++t) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        int nst = n_states[t];
        int nsn = n_states[t + 1];
        const int32_t* c_cur = syn_codons + t * 6;
        const int32_t* c_nxt = syn_codons + (t + 1) * 6;
        const double* p_nxt = syn_probs + (t + 1) * 6;

        for (int jc = 0; jc < nst; ++jc) {
            int cc = c_cur[jc];
            for (int jn = 0; jn < nsn; ++jn) {
                int cn = c_nxt[jn];
                double pn = p_nxt[jn];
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

    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        int nsl = n_states[n_cod - 1];
        for (int j = 0; j < nsl; ++j) s += cur[k * 6 + j];
        if (s > 0.0) {
            out_log2_pmf[k] = std::log2(s) + acc_log2_scale;
        } else {
            out_log2_pmf[k] = -1e9;
        }
    }
}

// Exact Conditioned Shadowing Theorem via Forward-Backward:
// Compute E_0[S_{f'} | S_f = target_k] under neutral synonymous codon usage q_hat.
// Returns -1.0 if P_0(S_f = target_k) == 0.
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
    if (n_cod <= 0 || target_k < 0) return -1.0;
    int K = target_k + 1;
    int stride = K * 6;
    std::vector<double> alpha(n_cod * stride, 0.0);
    std::vector<double> beta(n_cod * stride, 0.0);

    // Forward pass (alpha[t, k, j] = prob of arriving at codon t with k f-stops)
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
                double pn = p_nxt[jn];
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

    // Backward pass: beta[t, k, j] = prob of ending with target_k total f-stops given state (t, k, j)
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
                double pn = p_nxt[jn];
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

    // Sum expected S_{f'} across transitions t = 0 .. n_cod - 2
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
                double pn = p_nxt[jn];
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

    // Handle terminal codon c_{N-1} if secondary frame f' is Frame -0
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
