#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"

constexpr int gdn_cols_per_warp = 4;

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const float * beta_pre,
                                     float *       beta_sig,
                                     const float * s_base,
                                     const int32_t * s_rows,
                                     int64_t       s_row_stride,
                                     float *       s_gather_dst,
                                     int64_t       t_start,   // first token of this batch to process
                                     int64_t       n_proc) {  // number of tokens to process (t_start .. t_start + n_proc)
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v + t_start * H * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    // With the GET_ROWS folded in, read straight from the cache row and write the same values to
    // the folded GET_ROWS node's dst (node-preserving).  Each element is read and written by the
    // same thread, so input and output may share an address.
    if (s_rows != nullptr) {
        const float * src = s_base + (int64_t) s_rows[sequence] * s_row_stride + h_idx * S_v * S_v + col * S_v;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r]  = src[i];
        }
        if (s_gather_dst != nullptr) {
            float * gd = s_gather_dst + state_in_offset + col * S_v;
            #pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                gd[i]       = s_shard[r];
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r]  = curr_state[i];
        }
    }

    for (int t = 0; t < n_proc; t++) {
        const int64_t tt = t_start + t;
        const float * q_t = q + iq3 * sq3 + tt * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + tt * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + tt * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + tt * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        // Apply beta's sigmoid here when beta_sig != nullptr.  The expression must stay identical
        // to op_sigmoid in unary.cu -- that is what makes the result bit-identical.
        float beta_val;
        if (beta_sig != nullptr) {
            beta_val = 1.0f / (1.0f + expf(-beta_pre[gb_offset]));
            // Also write the folded SIGMOID node's dst; exactly one thread writes each element.
            if (lane == 0 && threadIdx.y == 0 && blockIdx.z == 0) {
                beta_sig[gb_offset] = beta_val;
            }
        } else {
            beta_val = *beta_t;
        }

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Chunked parallel-scan kernels for prefill (S_v = 128, keep_rs=false only).
//
// The token loop above is a serial state chain. These split the tokens into
// chunks of C and evaluate each chunk with the closed-form chunk recurrence
// (T = (I+M)^{-1} matrix built per chunk, state/outputs expressed through it),
// then chain the chunks. One 512-thread CTA per (sequence, head); 1 CTA/SM.
//
// smem rows are padded to 132 floats (16B-aligned, +1 bank/row) so float4 dot
// products stay bank-conflict-free.
// ---------------------------------------------------------------------------

// acc[r][c] = (T @ X)[gr*4+r, gc*2+c]; T is [32][36] (upper tri = 0)
static __device__ __forceinline__ void gdn_chunked_tx(const float * __restrict__ Tsm,
                                                      const float * __restrict__ X,
                                                      int xs, int gr, int gc,
                                                      float acc[4][2]) {
    #pragma unroll
    for (int m = 0; m < 32; m++) {
        const float x0 = X[m*xs + gc*2 + 0];
        const float x1 = X[m*xs + gc*2 + 1];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const float tv = Tsm[(gr*4 + r)*36 + m];
            acc[r][0] += tv * x0;
            acc[r][1] += tv * x1;
        }
    }
}

// GDN: S_t = gamma_t S_{t-1} + k_t beta_t (v_t - gamma_t (S_{t-1}^T k_t)), C = 32.
//
// Numerics: a strongly decaying head (per-token decay well below 1) drives the
// chunk cumprod gamma = exp(L) below the fp32 range inside a chunk, so 1/gamma
// overflows. All gamma factors are therefore balanced by the per-chunk reference
// r = exp(L_c/2) (L_c = total chunk log-decay): the kernel computes
//   M1'  = r M1 = beta (T@(V o (r/gamma)) - r T@KS0T)
//   O    = (gamma_t/r) (r QS0T + ((q.k) o T) @ M1')
//   S_out = r (r S_in + K^T M1')
// so every intermediate stays within [exp(-|L_c|/2), exp(|L_c|/2)]. Chunks with
// |L_c| > 160 would push those products past the fp32 range, so they fall back
// to the exact sequential recurrence (per-token gamma only, no overflow).
constexpr int gdn_chunked_gdn_smem_bytes = (32*132 + 32*132 + 32*36 + 96 + 16*132 + 33) * (int)sizeof(float);

__global__ void __launch_bounds__(512, 1)
gated_delta_net_chunked_gdn(const float * q,
                            const float * k,
                            const float * v,
                            const float * g,
                            const float * beta,
                            const float * curr_state,
                            float *       dst,
                            float *       state,
                            int64_t       H,
                            int64_t       n_tokens,
                            int64_t       sq1, int64_t sq2, int64_t sq3,
                            int64_t       sv1, int64_t sv2, int64_t sv3,
                            int64_t       sb1, int64_t sb2, int64_t sb3,
                            const uint3   neqk1_magic,
                            const uint3   rq3_magic,
                            float         scale,
                            const float * beta_pre,
                            float *       beta_sig,
                            const float * s_base,
                            const int32_t * s_rows,
                            int64_t       s_row_stride,
                            float *       s_gather_dst,
                            int64_t       t_start) {
    constexpr int S_v = 128;
    constexpr int C = 32;
    // Strides padded to 33/36 floats (16B-aligned rows) so dots can use float4
    // and smem banks stay conflict-free (132 = 4*33 -> +1 bank per row).
    constexpr int KN_S = 132, UO_S = 132, T_S = 36;
    constexpr int N_KN = C*KN_S, N_UO = C*UO_S, N_T = C*T_S;
    constexpr int ST_S = 132;                   // S tile row stride (padded)
    extern __shared__ float smem[];
    float * Knat = smem;                        // [32][132]
    float * Uob  = smem + N_KN;                 // [32][132]
    float * Tsm  = smem + N_KN + N_UO;          // [32][36]
    float * gam  = Tsm + N_T;                   // [32] rescaled gamma_t = exp(L_t - L_c/2)
    float * bet  = gam + C;                     // [32]
    float * invgam = bet + C;                   // [32] rescaled 1/gamma_t = exp(L_c/2 - L_t)
    float * Stile = invgam + C;                 // [16][132] S tile: Stile[i][col]
    float * gam_log = Stile + 16*ST_S;          // [32] L_t, log cumprod through token t
    float * lchunk  = gam_log + C;              // [1]  L_c, total chunk log-decay

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int th = threadIdx.x;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * k_h = k + (int64_t)iq3 * sq3 + (int64_t)iq1 * sq1 + t_start * sq2;
    const float * q_h = q + (int64_t)iq3 * sq3 + (int64_t)iq1 * sq1 + t_start * sq2;
    const float * v_h = v + (int64_t)sequence * sv3 + (int64_t)h_idx * sv1 + t_start * sv2;
    const float * g_h = g + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2;
    const float * b_h = beta + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2;
    // Same base offsets as b_h, for the folded sigmoid (read from the pre-sigmoid input,
    // write the result to the SIGMOID node's dst)
    const float * bp_h = (beta_pre != nullptr ? beta_pre : beta) + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2;
    float * bs_h = (beta_sig != nullptr) ? beta_sig + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2 : nullptr;
    float * dst_h = dst + ((int64_t)sequence * n_tokens * H + t_start * H + (int64_t)h_idx) * S_v;
    const float * s_in0 = curr_state + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
    float * s_out = state + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
    // With the GET_ROWS folded in, read the state straight from the cache row and write the same
    // values to the folded GET_ROWS node's dst (node-preserving).
    if (s_rows != nullptr) {
        s_in0 = s_base + (int64_t) s_rows[sequence] * s_row_stride + (int64_t)h_idx * S_v * S_v;
        if (s_gather_dst != nullptr) {
            float * gd = s_gather_dst + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
            for (int i = th; i < S_v * S_v; i += 512) {
                gd[i] = s_in0[i];
            }
        }
    }

    for (int i = th; i < N_T; i += 512) Tsm[i] = 0.0f;

    const int n_chunks = (int)((n_tokens - t_start) / C);
    float accQ[4][2] = {};

    for (int c = 0; c < n_chunks; c++) {
        const int t0 = c * C;

        // ---- phase 1: log gamma scan (warp 0) in parallel with K -> Knat ----
        if (th < 32) {
            const float raw = g_h[(int64_t)(t0 + th) * sb2];
            float sum = raw;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float s = __shfl_up_sync(0xffffffffu, sum, off);
                if (th >= off) sum += s;
            }
            gam_log[th] = sum;      // L_t: log cumprod of exp(g) through token t0+th
            // L_c = total chunk log-decay = the final prefix sum (lane 31).
            // The shuffle must run on the whole warp: a lane reading a register
            // of a lane that does not execute the instruction gets garbage.
            const float ltotal = __shfl_sync(0xffffffffu, sum, 31);
            if (th == 0) *lchunk = ltotal;
            // Folded sigmoid: identical to op_sigmoid in unary.cu (bit-identical result); the
            // loading thread also writes the folded SIGMOID node's dst (exactly one write each).
            float bv;
            if (beta_sig != nullptr) {
                bv = 1.0f / (1.0f + expf(-bp_h[(int64_t)(t0 + th) * sb2]));
                bs_h[(int64_t)(t0 + th) * sb2] = bv;
            } else {
                bv = b_h[(int64_t)(t0 + th) * sb2];
            }
            bet[th] = bv;
        }
        {
            const int tl = th / 16;
            const int i0 = 8 * (th % 16);
            const float4 * kr = reinterpret_cast<const float4 *>(k_h + (int64_t)(t0 + tl) * sq2 + i0);
            *reinterpret_cast<float4 *>(Knat + tl*KN_S + i0)     = kr[0];
            *reinterpret_cast<float4 *>(Knat + tl*KN_S + i0 + 4) = kr[1];
        }
        __syncthreads();
        // The rescaled intermediates stay below the fp32 range only for
        // |L_c| <= ~160 (the T@(V/r) products scale with exp(|L_c|/2));
        // beyond that, run the chunk with the exact sequential recurrence
        // (the same math as gated_delta_net_cuda, per-token gamma only).
        if (fabsf(*lchunk) > 160.0f) {
            // Exact sequential recurrence for strongly decaying chunks.
            // Layout: warp w owns V-dim cols 8w..8w+7, lane l owns the K-dim
            // rows 4l..4l+3 of those cols (32 state regs). Both the kv dot
            // (k.S) and the O dot (q.S) reduce over rows, and the rows are
            // split across the 32 lanes, so each dot finishes with a full-warp
            // shfl tree: no smem, no syncs inside the token loop.
            const float * Sbuf = (c == 0 ? s_in0 : s_out);
            const int w = th / 32, lane = th % 32;
            const int c0 = 8 * w;              // first V-dim col of this warp
            const int i0 = 4 * lane;           // first K-dim row of this lane
            float Ss[4][8];                    // Ss[r][d] = S[i0+r][c0+d]
            #pragma unroll
            for (int d = 0; d < 8; d++)
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    Ss[r][d] = Sbuf[(c0 + d)*S_v + i0 + r];
            for (int tt = t0; tt < t0 + C; tt++) {
                const float gv = expf(g_h[(int64_t)tt * sb2]);
                // The folded-sigmoid write already happened in phase 1; read the pre-sigmoid
                // value and apply the same sigmoid expression here.
                const float bv = (beta_sig != nullptr)
                    ? 1.0f / (1.0f + expf(-bp_h[(int64_t)tt * sb2]))
                    : b_h[(int64_t)tt * sb2];
                const float * kt = k_h + (int64_t)tt * sq2;
                const float * qt = q_h + (int64_t)tt * sq2;
                const float * vt = v_h + (int64_t)tt * sv2;
                float kv[8];
                #pragma unroll
                for (int d = 0; d < 8; d++) {
                    float x = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        x = fmaf(kt[i0 + r], Ss[r][d], x);
                    x += __shfl_xor_sync(0xffffffffu, x, 1);
                    x += __shfl_xor_sync(0xffffffffu, x, 2);
                    x += __shfl_xor_sync(0xffffffffu, x, 4);
                    x += __shfl_xor_sync(0xffffffffu, x, 8);
                    x += __shfl_xor_sync(0xffffffffu, x, 16);
                    kv[d] = x;
                }
                float del[8];
                #pragma unroll
                for (int d = 0; d < 8; d++)
                    del[d] = (vt[c0 + d] - gv * kv[d]) * bv;
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    #pragma unroll
                    for (int d = 0; d < 8; d++)
                        Ss[r][d] = gv * Ss[r][d] + kt[i0 + r] * del[d];
                float Oo[8];
                #pragma unroll
                for (int d = 0; d < 8; d++) {
                    float x = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        x = fmaf(qt[i0 + r], Ss[r][d], x);
                    x += __shfl_xor_sync(0xffffffffu, x, 1);
                    x += __shfl_xor_sync(0xffffffffu, x, 2);
                    x += __shfl_xor_sync(0xffffffffu, x, 4);
                    x += __shfl_xor_sync(0xffffffffu, x, 8);
                    x += __shfl_xor_sync(0xffffffffu, x, 16);
                    Oo[d] = x;
                }
                if (lane < 8)
                    dst_h[(int64_t)tt * H * S_v + c0 + lane] = Oo[lane] * scale;
            }
            #pragma unroll
            for (int d = 0; d < 8; d++)
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    s_out[(c0 + d)*S_v + i0 + r] = Ss[r][d];
            continue;
        }
        // balanced rescale (see comment above): r = exp(L_c/2), gam = gamma/r, invgam = r/gamma
        const float hLc = 0.5f * *lchunk;
        if (th < 32) {
            gam[th] = expf(gam_log[th] - hLc);
            invgam[th] = expf(hLc - gam_log[th]);
        }
        const float gcf = expf(hLc);
        __syncthreads();

        // ---- phase 2: A = tril(beta_m k_i.k_m) into Uob, T = (I+A)^{-1} into Tsm ----
        // Warp-level dots: lane l takes column j = l; the 128-dim dot is split as
        // 32 lanes x 4 floats (float4). A rows are independent: warp w does rows w
        // and w+16. T rows form a sequential chain (row R needs all rows < R), so
        // warp 0 walks rows 1..31 in order, lane l -> output j = l.
        {
            const int w = th / 32, lane = th % 32;
            #pragma unroll
            for (int rep = 0; rep < 2; rep++) {
                const int row = w + rep * 16;
                if (row > 0 && lane < row) {
                    const float4 * kr4 = reinterpret_cast<const float4 *>(Knat + row*KN_S);
                    const float4 * kj4 = reinterpret_cast<const float4 *>(Knat + lane*KN_S);
                    float4 d = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int i4 = 0; i4 < S_v/4; i4++) {
                        const float4 a = kr4[i4], b = kj4[i4];
                        d.x += a.x * b.x; d.y += a.y * b.y;
                        d.z += a.z * b.z; d.w += a.w * b.w;
                    }
                    Uob[row*UO_S + lane] = bet[lane] * (d.x + d.y + d.z + d.w);
                }
            }
            __syncthreads();
            if (w == 0) {
                if (lane == 0) Tsm[0*T_S + 0] = 1.0f;
                for (int row = 1; row < C; row++) {
                    if (lane == row) Tsm[row*T_S + row] = 1.0f;
                    float acc = 0.0f;
                    if (lane < row) {
                        #pragma unroll 4
                        for (int m = lane; m < row; m++)
                            acc = fmaf(-Uob[row*UO_S + m], Tsm[m*T_S + lane], acc);
                    }
                    if (lane < row) Tsm[row*T_S + lane] = acc;
                }
            }
        }
        __syncthreads();

        // ---- phase 3: S pass: KS0T -> Uob (over A), QS0T -> accQ (regs) ----
        // The 128x128 state streams through 16-i tiles staged in Stile with
        // coalesced global loads; the per-(col,i) reads then hit smem instead of
        // scattered 1 KB-strided global lines.
        {
            const float * Sbuf = (c == 0 ? s_in0 : s_out);
            const int gr = th / 64, gc = th % 64;
            float accK[4][2] = {};
            accQ[0][0]=accQ[0][1]=accQ[1][0]=accQ[1][1]=accQ[2][0]=accQ[2][1]=accQ[3][0]=accQ[3][1]=0.0f;
            const float4 * S4g = reinterpret_cast<const float4 *>(Sbuf);
            const float4 * Q4 = reinterpret_cast<const float4 *>(q_h);
            const float4 * Kn4 = reinterpret_cast<const float4 *>(Knat);
            #pragma unroll
            for (int t16 = 0; t16 < S_v/16; t16++) {
                const int i0 = t16 * 16;
                // stage Stile: thread th -> col = th/4, 4 i at i0 + 4*(th%4)
                {
                    const int scol = th / 4, si4 = th % 4;
                    const float4 sv = S4g[scol*(S_v/4) + i0/4 + si4];
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++)
                        Stile[(si4*4 + jj)*ST_S + scol] = (&sv.x)[jj];
                }
                __syncthreads();
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    float4 kv4[4], qv4[4];
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        kv4[r] = Kn4[(gr*4 + r)*(KN_S/4) + i0/4 + it];
                        qv4[r] = Q4[(int64_t)(t0 + gr*4 + r) * (sq2/4) + i0/4 + it];
                    }
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        const int il = it*4 + jj;
                        const float2 s2 = reinterpret_cast<const float2 *>(Stile)[il*(ST_S/2) + gc];
                        const float s0 = s2.x, s1 = s2.y;
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            const float * kp = reinterpret_cast<const float *>(&kv4[r]);
                            const float * qp = reinterpret_cast<const float *>(&qv4[r]);
                            accK[r][0] += kp[jj] * s0;
                            accK[r][1] += kp[jj] * s1;
                            accQ[r][0] += qp[jj] * s0;
                            accQ[r][1] += qp[jj] * s1;
                        }
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                Uob[(gr*4 + r)*UO_S + gc*2 + 0] = accK[r][0];
                Uob[(gr*4 + r)*UO_S + gc*2 + 1] = accK[r][1];
            }
        }
        __syncthreads();

        // ---- phase 4: Uo = beta * (T @ (V/gamma, from L1)) -> regs ----
        {
            const int gr = th / 64, gc = th % 64;
            float accU[4][2] = {};
            #pragma unroll
            for (int m = 0; m < C; m++) {
                const float ig = invgam[m];
                const float v0 = v_h[(int64_t)(t0 + m) * sv2 + gc*2 + 0] * ig;
                const float v1 = v_h[(int64_t)(t0 + m) * sv2 + gc*2 + 1] * ig;
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    const float tv = Tsm[(gr*4 + r)*T_S + m];
                    accU[r][0] += tv * v0;
                    accU[r][1] += tv * v1;
                }
            }
            // ---- phase 5: Ws0 = beta * (T @ KS0T, in Uob); M1 = Uo - Ws0 -> Uob ----
            float accW[4][2] = {};
            gdn_chunked_tx(Tsm, Uob, UO_S, gr, gc, accW);
            __syncthreads();  // all KS0T reads must finish before any M1 write (Uob in-place)
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int t = gr*4 + r;
                // M1' = r M1 = beta (T@V'' - r T@KS0T)
                Uob[t*UO_S + gc*2 + 0] = bet[t] * (accU[r][0] - gcf * accW[r][0]);
                Uob[t*UO_S + gc*2 + 1] = bet[t] * (accU[r][1] - gcf * accW[r][1]);
            }
        }
        __syncthreads();

        // ---- phase 6: Mq = gamma_t (q_t . k_m), m <= t -> Tsm ----
        // Warp-level dots: warp w does rows t = w, w+16; lane l -> m = l.
        {
            const int w = th / 32, lane = th % 32;
            const float4 * Q4 = reinterpret_cast<const float4 *>(q_h);
            const float4 * Kn4 = reinterpret_cast<const float4 *>(Knat);
            #pragma unroll
            for (int rep = 0; rep < 2; rep++) {
                const int t = w + rep * 16;
                if (lane <= t) {
                    const float4 * qt4 = Q4 + (int64_t)(t0 + t) * (sq2/4);
                    const float4 * km4 = Kn4 + lane*(KN_S/4);
                    float4 d = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int i4 = 0; i4 < S_v/4; i4++) {
                        const float4 a = qt4[i4], b = km4[i4];
                        d.x += a.x * b.x; d.y += a.y * b.y;
                        d.z += a.z * b.z; d.w += a.w * b.w;
                    }
                    // Mq' = q_t . k_m (the gamma_t factor is applied in phase 7 as gamma_t/r)
                    Tsm[t*T_S + lane] = (d.x + d.y + d.z + d.w);
                }
            }
        }
        __syncthreads();

        // ---- phase 7: O = (gamma_t/r) (r QS0T + Mq' @ M1') -> dst ----
        {
            const int gr = th / 64, gc = th % 64;
            float accO[4][2];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                accO[r][0] = gcf * accQ[r][0];
                accO[r][1] = gcf * accQ[r][1];
            }
            #pragma unroll 4
            for (int m = 0; m < C; m++) {
                const float mv0 = Uob[m*UO_S + gc*2 + 0];
                const float mv1 = Uob[m*UO_S + gc*2 + 1];
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    const float mq = Tsm[(gr*4 + r)*T_S + m];
                    accO[r][0] += mq * mv0;
                    accO[r][1] += mq * mv1;
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int64_t off = (int64_t)(t0 + gr*4 + r) * H * S_v;
                dst_h[off + gc*2 + 0] = gam[gr*4 + r] * accO[r][0] * scale;
                dst_h[off + gc*2 + 1] = gam[gr*4 + r] * accO[r][1] * scale;
            }
        }
        __syncthreads();

        // ---- phase 8: S_out = gamma_c (S + K^T M1) -> state (in-place safe:
        // each (col,i) is read and written by the same thread) ----
        // Thread map: i = th%128, col groups cg = cb*4 + th/128 over cb 0..7
        // (32 groups of 4 cols -> all 128 cols). Per warp the K loads are
        // conflict-free (i = lane) and the M1 loads hit 4 consecutive banks.
        {
            const float * Sbuf = (c == 0 ? s_in0 : s_out);
            const int cgb = th / 128, i = th % 128;
            #pragma unroll
            for (int cb = 0; cb < 8; cb++) {
                const int cg = cb*4 + cgb;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 4
                for (int tl = 0; tl < C; tl++) {
                    const float kt = Knat[tl*KN_S + i];
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        acc[r] = fmaf(kt, Uob[tl*UO_S + cg*4 + r], acc[r]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    // S_out = gamma_c (S_in + K^T M1) = r (r S_in + K^T M1')
                    s_out[(cg*4 + r)*S_v + i] = gcf * (gcf * Sbuf[(cg*4 + r)*S_v + i] + acc[r]);
            }
        }
        __syncthreads();
    }
}

// KDA: S_t = (exp g_t) o S_{t-1} + k_t beta_t (v_t - ((exp g_t) o S_{t-1})^T k_t), C = 16.
//
// Per-dim decay makes the chunk recurrence live in "R space" (R = S divided by the
// chunk cumprod): R_t = R_{t-1} + beta_t p_t (v_t - qtilde_t^T R_{t-1}) with
// p_t = k_t / Gcum_t, qtilde_t = Gcum_t o k_t. M[i][m] = beta_m (qtilde_i . p_m),
// T = (I+M)^{-1}, M1 = beta o T (V - A0) with A0 = (Gcum o K)^T S_in (G_in cancels),
// S_out = Gcum_C o (S_in + (K o Gcum^{-1})^T M1),
// O[t]  = ((Gcum_t o q_t)^T S_in) + sum_s beta_s ((Gcum_t o q_t) . p_s) (v_s - a_s),
// a[t]  = (T@A0)[t] - (T@V)[t] + V[t].
//
// Numerics (same treatment as the GDN kernel, per dim d): a strongly decaying
// dim underflows Gcum[d] inside a chunk and p = k / Gcum overflows. With the
// per-dim reference r[d] = exp(L_c[d]/2) (L_c[d] = total dim log-decay):
//   p'   = p o r = k o exp(-Lcum + L_c/2)          (finite)
//   Kq'  = (Gcum o k) / r = k o exp(Lcum - L_c/2)  (finite; M = beta (Kq' . p') = beta (Kq . p))
//   A0   = (Kq')^T S_in with r[d] applied per dim in the Spass  (= (Gcum o k)^T S_in)
//   O    uses (Gcum' o q) . p'  (= (Gcum o q) . p)
//   S_out = Gcum_C o S_in + r o (p'^T M1)
//   (Gcum_C = r^2, so Gcum_C o (S_in + (k o Gcum_C^{-1})^T M1) = Gcum_C o S_in + r o (p'^T M1).)
constexpr int gdn_chunked_kda_smem_bytes = (16*132 + 16*132 + 16*132 + 16*128 + 16*32 + 16*132 + 16 + 3*128) * (int)sizeof(float);

__global__ void __launch_bounds__(512, 1)
gated_delta_net_chunked_kda(const float * q,
                            const float * k,
                            const float * v,
                            const float * g,
                            const float * beta,
                            const float * curr_state,
                            float *       dst,
                            float *       state,
                            int64_t       H,
                            int64_t       n_tokens,
                            int64_t       sq1, int64_t sq2, int64_t sq3,
                            int64_t       sv1, int64_t sv2, int64_t sv3,
                            int64_t       sb1, int64_t sb2, int64_t sb3,
                            const uint3   neqk1_magic,
                            const uint3   rq3_magic,
                            float         scale,
                            const float * beta_pre,
                            float *       beta_sig,
                            const float * s_base,
                            const int32_t * s_rows,
                            int64_t       s_row_stride,
                            float *       s_gather_dst,
                            int64_t       t_start) {
    constexpr int S_v = 128;
    constexpr int C = 16;
    constexpr int KN_S = 132, GC_S = 132, UO_S = 128, T_S = 32, ST_S = 132;
    extern __shared__ float smem[];
    float * Knat = smem;                       // [16][132] chunk K -> Kq' = (Gcum o k) / r (P1.5)
    float * Lcum = smem + C*KN_S;              // [16][132] log cumprod -> Gcum' = Gcum / r (P1.5)
    float * Kp   = Lcum + C*GC_S;              // [16][132] p' = p o r (p-space K)
    float * Uob  = Kp + C*KN_S;                // [16][128] M -> A0 -> M1 -> a
    float * Tsm  = Uob + C*UO_S;               // [16][32]  T -> Mq2 (invbet at Tsm[16..31])
    float * Stile = Tsm + C*T_S;               // [16][132] S tile staging
    float * bet  = Stile + 16*ST_S;            // [16]
    float * invbet = Tsm + 16;                 // [16] (Tsm padding cols 16..31 of row 0)
    float * rvec   = bet + 16;                 // [128] r[d] = exp(L_c[d]/2)
    float * hLcvec = rvec + 128;               // [128] L_c[d]/2 (exact)
    float * gCvec  = hLcvec + 128;             // [128] true Gcum_C[d] = exp(L_c[d])

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int th = threadIdx.x;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * k_h = k + (int64_t)iq3 * sq3 + (int64_t)iq1 * sq1 + t_start * sq2;
    const float * q_h = q + (int64_t)iq3 * sq3 + (int64_t)iq1 * sq1 + t_start * sq2;
    const float * v_h = v + (int64_t)sequence * sv3 + (int64_t)h_idx * sv1 + t_start * sv2;
    const float * g_h = g + ((int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2) * S_v;
    const float * b_h = beta + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2;
    // Same base offsets as b_h, for the folded sigmoid (read from the pre-sigmoid input,
    // write the result to the SIGMOID node's dst)
    const float * bp_h = (beta_pre != nullptr ? beta_pre : beta) + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2;
    float * bs_h = (beta_sig != nullptr) ? beta_sig + (int64_t)sequence * sb3 + (int64_t)h_idx * sb1 + t_start * sb2 : nullptr;
    float * dst_h = dst + ((int64_t)sequence * n_tokens * H + t_start * H + (int64_t)h_idx) * S_v;
    const float * s_in0 = curr_state + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
    float * s_out = state + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
    // With the GET_ROWS folded in, read the state straight from the cache row and write the same
    // values to the folded GET_ROWS node's dst (node-preserving).
    if (s_rows != nullptr) {
        s_in0 = s_base + (int64_t) s_rows[sequence] * s_row_stride + (int64_t)h_idx * S_v * S_v;
        if (s_gather_dst != nullptr) {
            float * gd = s_gather_dst + ((int64_t)sequence * H + (int64_t)h_idx) * S_v * S_v;
            for (int i = th; i < S_v * S_v; i += 512) {
                gd[i] = s_in0[i];
            }
        }
    }

    const float4 * Q4 = reinterpret_cast<const float4 *>(q_h);

    for (int i = th; i < C*T_S; i += 512) Tsm[i] = 0.0f;

    const int n_chunks = (int)((n_tokens - t_start) / C);
    float accQ[2][2] = {};   // (Gcum o Q)^T S_in, 2 rows x 2 cols per thread (P3/P9 map)

    for (int c = 0; c < n_chunks; c++) {
        const int t0 = c * C;

        // ---- P1: Lcum[t][d] = cumsum_{s<=t} g_s[d] (log cumprod, no underflow);
        //      K -> Knat; bet ----
        {
            const int d = th % 128;
            float lg = 0.0f;
            #pragma unroll
            for (int t = 0; t < C; t++) {
                lg += g_h[(int64_t)(t0 + t) * (sb2 * S_v) + d];
                Lcum[t*GC_S + d] = lg;
            }
        }
        {
            const int tl = th / 32;
            const int i0 = 4 * (th % 32);
            const float4 * kr = reinterpret_cast<const float4 *>(k_h + (int64_t)(t0 + tl) * sq2 + i0);
            *reinterpret_cast<float4 *>(Knat + tl*KN_S + i0) = kr[0];
        }
        if (th < C) {
            // Folded sigmoid: identical to op_sigmoid in unary.cu (bit-identical result); the
            // loading thread also writes the folded SIGMOID node's dst (exactly one write each).
            float b;
            if (beta_sig != nullptr) {
                b = 1.0f / (1.0f + expf(-bp_h[(int64_t)(t0 + th) * sb2]));
                bs_h[(int64_t)(t0 + th) * sb2] = b;
            } else {
                b = b_h[(int64_t)(t0 + th) * sb2];
            }
            bet[th] = b;
            invbet[th] = __fdividef(1.0f, b);
        }
        __syncthreads();
        // per-dim balanced rescale (see comment above)
        if (th < S_v) {
            const float lc = Lcum[(C-1)*GC_S + th];
            const float hl = 0.5f * lc;
            hLcvec[th] = hl;
            rvec[th]   = expf(hl);
            gCvec[th]  = expf(lc);
        }
        __syncthreads();
        // ---- P1.5: Kp := p' = p o r, Knat := Kq' = (Gcum o k) / r, Lcum := Gcum' = Gcum / r ----
        for (int i = th; i < C*S_v; i += 512) {
            const int t = i / S_v, d = i % S_v;
            const float kv  = Knat[t*KN_S + d];
            const float lgv = Lcum[t*GC_S + d];
            const float hl  = hLcvec[d];
            Kp[t*KN_S + d]   = kv * expf(-lgv + hl);
            Knat[t*KN_S + d] = kv * expf(lgv - hl);
            Lcum[t*GC_S + d] = expf(lgv - hl);
        }
        __syncthreads();
        const float4 * K4 = reinterpret_cast<const float4 *>(Knat);
        const float4 * G4 = reinterpret_cast<const float4 *>(Lcum);
        const float4 * Kp4 = reinterpret_cast<const float4 *>(Kp);

        // ---- P2: M[t][s] = beta_s (Kq_t . Kp_s) into Uob; T chain into Tsm ----
        // (Kq = G_t o k_t, Kp = k_s o G_s^{-1}, both precomputed in P1.5.)
        // 16 warps, one row each (C = 16).
        {
            const int w = th / 32, lane = th % 32;
            const int t = w;
            if (lane < t) {
                    const float4 * kt4 = K4 + t*(KN_S/4);
                    const float4 * kp4 = Kp4 + lane*(KN_S/4);
                    float4 d4 = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int i4 = 0; i4 < S_v/4; i4++) {
                        const float4 kt = kt4[i4], kp = kp4[i4];
                        d4.x += kt.x * kp.x;
                        d4.y += kt.y * kp.y;
                        d4.z += kt.z * kp.z;
                        d4.w += kt.w * kp.w;
                    }
                    Uob[t*UO_S + lane] = bet[lane] * (d4.x + d4.y + d4.z + d4.w);
            }
            __syncthreads();
            // T = (I+M)^{-1}: warp w computes column s = w (columns are independent);
            // T[t][s] = -sum_{m=s}^{t-1} M[t][m] T[m][s] (m-sum over the warp), T[s][s] = 1.
            if (lane == 0) Tsm[w*T_S + w] = 1.0f;
            __syncwarp();
            for (int t2 = w + 1; t2 < C; t2++) {
                const int active = t2 - w;
                float v = 0.0f;
                if (lane < active)
                    v = -Uob[t2*UO_S + (w + lane)] * Tsm[(w + lane)*T_S + w];
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) Tsm[t2*T_S + w] = v;
                __syncwarp();
            }
        }
        __syncthreads();

        // ---- P3: Spass: A0 = (Gcum o K)^T S_in -> Uob;
        //          (Gcum o Q)^T S_in -> accQ (regs, for O) ----
        // Thread map: row pair rp = th/64 (rows rp*2, rp*2+1), col pair cp = th%64
        // (cols cp*2, cp*2+1); 16-row S tiles staged in Stile, 2 cols per float2 read.
        {
            const float * Sbuf = (c == 0 ? s_in0 : s_out);
            const int rp = th / 64, cp = th % 64;
            const int r0 = rp * 2;
            float accA[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
            accQ[0][0] = accQ[0][1] = accQ[1][0] = accQ[1][1] = 0.0f;
            const float4 * S4g = reinterpret_cast<const float4 *>(Sbuf);
            const float4 * Kn4 = K4;
            const float4 * Gc4 = G4;
            #pragma unroll
            for (int t16 = 0; t16 < S_v/16; t16++) {
                const int i0 = t16 * 16;
                {
                    const int scol = th / 4, si4 = th % 4;
                    const float4 sv = S4g[scol*(S_v/4) + i0/4 + si4];
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++)
                        Stile[(si4*4 + jj)*ST_S + scol] = (&sv.x)[jj];
                }
                __syncthreads();
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    float4 kv4[2], qv4[2], gv4[2];
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        kv4[r] = Kn4[(r0 + r)*(KN_S/4) + i0/4 + it];   // Kq' = (Gcum o k) / r
                        qv4[r] = Q4[(int64_t)(t0 + r0 + r) * (sq2/4) + i0/4 + it];
                        gv4[r] = Gc4[(r0 + r)*(GC_S/4) + i0/4 + it];   // Gcum' = Gcum / r
                    }
                    // A0 / accQ use the true (Gcum o k) and (Gcum o q): reapply r[d] per dim
                    const float4 rr4 = *reinterpret_cast<const float4 *>(rvec + i0/4 + it);
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        const int il = it*4 + jj;
                        const float rr = (&rr4.x)[jj];
                        const float2 s2 = reinterpret_cast<const float2 *>(Stile)[il*(ST_S/2) + cp];
                        #pragma unroll
                        for (int r = 0; r < 2; r++) {
                            const float * kp = reinterpret_cast<const float *>(&kv4[r]);
                            const float * qp = reinterpret_cast<const float *>(&qv4[r]);
                            const float * gp = reinterpret_cast<const float *>(&gv4[r]);
                            accA[r][0] += (rr * kp[jj]) * s2.x;
                            accA[r][1] += (rr * kp[jj]) * s2.y;
                            accQ[r][0] += (rr * gp[jj] * qp[jj]) * s2.x;
                            accQ[r][1] += (rr * gp[jj] * qp[jj]) * s2.y;
                        }
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                Uob[(r0 + r)*UO_S + cp*2 + 0] = accA[r][0];
                Uob[(r0 + r)*UO_S + cp*2 + 1] = accA[r][1];
            }
        }
        __syncthreads();

        // ---- P4: accU[t] = sum_s T[t][s] V[s] (regs; beta_t applied at the M1 write;
        //      P5.5/P9 need the unscaled T@V) ----
        const int gr = th / 128, gc = th % 128;
        float accU[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int s = 0; s < C; s++) {
            const float vv = v_h[(int64_t)(t0 + s) * sv2 + gc];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                accU[r] += Tsm[(gr*4 + r)*T_S + s] * vv;
        }
        // ---- P5: Ws0[t] = beta_t (T @ A0); M1 = beta_t (T@V - T@A0) -> Uob ----
        float accW[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int s = 0; s < C; s++) {
            const float a0 = Uob[s*UO_S + gc];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                accW[r] += Tsm[(gr*4 + r)*T_S + s] * a0;
        }
        __syncthreads();  // A0 reads must finish before M1 overwrites Uob
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int t = gr*4 + r;
            accW[r] *= bet[t];
            Uob[t*UO_S + gc] = bet[t] * accU[r] - accW[r];   // M1 = beta_t (T@V - T@A0)
        }
        __syncthreads();

        // ---- P5.5: a[t] = (T@A0)[t] - (T@V)[t] + V[t] (regs) ----
        // sum_{s<t} T V = (T@V)[t] - T[t][t] V[t] = accU[r] - V[t]
        float accA2[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const float vt = v_h[(int64_t)(t0 + gr*4 + r) * sv2 + gc];
            accA2[r] = accW[r] * invbet[gr*4 + r] - accU[r] + vt;
        }

        // ---- P6: Mq2[t][s] = beta_s ((Gcum_t o Q_t) . p_s) -> Tsm (over T) ----
        // 16 warps, one row each (C = 16); s <= t (diagonal included).
        {
            const int w = th / 32, lane = th % 32;
            const int t = w;
            if (lane <= t) {
                    const float4 * qt4 = Q4 + (int64_t)(t0 + t) * (sq2/4);
                    const float4 * kp4 = Kp4 + lane*(KN_S/4);
                    const float4 * gt4 = G4 + t*(GC_S/4);
                    float4 d4 = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int i4 = 0; i4 < S_v/4; i4++) {
                        const float4 qt = qt4[i4], kp = kp4[i4];
                        const float4 gt = gt4[i4];
                        d4.x += (gt.x * qt.x) * kp.x;
                        d4.y += (gt.y * qt.y) * kp.y;
                        d4.z += (gt.z * qt.z) * kp.z;
                        d4.w += (gt.w * qt.w) * kp.w;
                    }
                    Tsm[t*T_S + lane] = bet[lane] * (d4.x + d4.y + d4.z + d4.w);
            }
        }
        __syncthreads();

        // ---- P7: S_out[i][col] = Gcum_C[i] S_in[i][col] + r[i] (p'^T M1)[i][col] ----
        // (Kp = p' = p o r from P1.5; Gcum_C = r^2, so the true
        //  Gcum_C o (S_in + (k o Gcum_C^{-1})^T M1) collapses to this form.)
        // Thread map: i = th%128 (conflict-free), 4-col groups cg = cb*4 + th/128.
        {
            const float * Sbuf = (c == 0 ? s_in0 : s_out);
            const int cgb = th / 128, i = th % 128;
            const float gC = gCvec[i];
            const float rv = rvec[i];
            #pragma unroll
            for (int cb = 0; cb < 8; cb++) {
                const int cg = cb*4 + cgb;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int tl = 0; tl < C; tl++) {
                    const float kt = Kp[tl*KN_S + i];
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        acc[r] = fmaf(kt, Uob[tl*UO_S + cg*4 + r], acc[r]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    s_out[(cg*4 + r)*S_v + i] = gC * Sbuf[(cg*4 + r)*S_v + i] + rv * acc[r];
            }
        }
        __syncthreads();

        // ---- P8: a -> Uob (over M1, no longer needed) ----
        #pragma unroll
        for (int r = 0; r < 4; r++)
            Uob[(gr*4 + r)*UO_S + gc] = accA2[r];
        __syncthreads();

        // ---- P9: O[t][col] = accQ + sum_s Mq2[t][s] (V[s] - a[s]) -> dst ----
        // Same 2x2 thread map as P3 (rp = th/64, cp = th%64).
        {
            const int rp = th / 64, cp = th % 64;
            const int r0 = rp * 2;
            float accO[2][2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                accO[r][0] = accQ[r][0];
                accO[r][1] = accQ[r][1];
            }
            #pragma unroll
            for (int s = 0; s < C; s++) {
                const float2 vv = *reinterpret_cast<const float2 *>(v_h + (int64_t)(t0 + s) * sv2 + cp*2);
                const float2 aa = *reinterpret_cast<const float2 *>(Uob + s*UO_S + cp*2);
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float tv = Tsm[(r0 + r)*T_S + s];
                    accO[r][0] += tv * (vv.x - aa.x);
                    accO[r][1] += tv * (vv.y - aa.y);
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                dst_h[(int64_t)(t0 + r0 + r) * H * S_v + cp*2 + 0] = accO[r][0] * scale;
                dst_h[(int64_t)(t0 + r0 + r) * H * S_v + cp*2 + 1] = accO[r][1] * scale;
            }
        }
        __syncthreads();
    }
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K,
        const float * beta_pre_d, float * beta_sig_d,
        const float * s_base_d, const int32_t * s_rows_d, int64_t s_row_stride, float * s_gather_dst_d,
        cudaStream_t stream) {
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    // Splitting a column over fewer lanes trades warp reductions for per-lane work, which only
    // pays off once there are enough tokens to hide the lower parallelism.  16 lanes per column
    // is cols_per_warp = 2; only S_v == 128 has a narrow instantiation.
    static const int lpc_env   = getenv("GGML_GDN_LPC") ? std::atoi(getenv("GGML_GDN_LPC")) : 0;
    static const int lpc_min_t = getenv("GGML_GDN_LPC_MIN_TOK") ? std::atoi(getenv("GGML_GDN_LPC_MIN_TOK")) : 32;
    const int cols_per_warp = (lpc_env == 16 && S_v == 128 && n_tokens >= lpc_min_t) ? 2 : gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    // Chunked parallel-scan for prefill (S_v = 128, keep_rs=false): the aligned
    // prefix runs on the chunked kernel, any trailing tokens (< C) run sequentially
    // on the state it leaves. Falls through to the sequential kernel otherwise.
    if constexpr (!keep_rs_t) {
        constexpr int C_chunk = KDA ? 16 : 32;
        if (S_v == 128 && n_tokens >= C_chunk) {
            const int64_t n_full = n_tokens - (n_tokens % C_chunk);
            dim3      grid_dims_c(H, n_seqs, 1);
            dim3      block_dims_c(512, 1, 1);
            if constexpr (KDA) {
                ggml_cuda_kernel_launch(gated_delta_net_chunked_kda,
                    ggml_cuda_kernel_launch_params(grid_dims_c, block_dims_c, gdn_chunked_kda_smem_bytes, stream),
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                    (int64_t)0);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_chunked_gdn,
                    ggml_cuda_kernel_launch_params(grid_dims_c, block_dims_c, gdn_chunked_gdn_smem_bytes, stream),
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                    (int64_t)0);
            }
            if (n_full < n_tokens) {
                // The trailing kernel continues from the state the chunked kernel just left,
                // which is its input state buffer (state_d), not the cache: with cache fusion off
                // the cache still holds the pre-batch state.  It also must not re-write the
                // folded GET_ROWS dst, which holds the pre-batch state.  The beta fold still
                // applies to its tokens.
                ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, false>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                    beta_pre_d, beta_sig_d, nullptr, nullptr, 0, nullptr,
                    n_full, n_tokens - n_full);
            }
            return;
        }
    }

    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                (int64_t)0, n_tokens);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                (int64_t)0, n_tokens);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                (int64_t)0, n_tokens);
            break;
        }
        case 128: {
            if (cols_per_warp == 2) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, 2>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                    (int64_t)0, n_tokens);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                    beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d,
                    (int64_t)0, n_tokens);
            }
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        bool fuse_beta_sigmoid, const ggml_cuda_gated_delta_net_fused_gather * gather) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    // When beta's sigmoid is folded in, src_beta (the SIGMOID node's dst) has not been written
    // yet, so read from its input and write the result to src_beta as well.
    const float * beta_pre_d = nullptr;
    float *       beta_sig_d = nullptr;
    if (fuse_beta_sigmoid) {
        GGML_ASSERT(src_beta->src[0] != nullptr);
        GGML_ASSERT(ggml_are_same_shape(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_are_same_stride(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_is_contiguous(src_beta->src[0]));
        beta_pre_d = (const float *) src_beta->src[0]->data;
        beta_sig_d = (float *) src_beta->data;
        GGML_ASSERT(beta_pre_d != nullptr && beta_sig_d != nullptr);
    }

    const float *   s_base_d       = nullptr;
    const int32_t * s_rows_d       = nullptr;
    int64_t         s_row_stride   = 0;
    float *         s_gather_dst_d = nullptr;
    if (gather != nullptr) {
        GGML_ASSERT(gather->base != nullptr && gather->rows != nullptr && gather->row_stride > 0);
        s_base_d       = gather->base;
        s_rows_d       = gather->rows;
        s_row_stride   = gather->row_stride;
        s_gather_dst_d = gather->gather_dst;
    }

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K,
                beta_pre_d, beta_sig_d, s_base_d, s_rows_d, s_row_stride, s_gather_dst_d, stream);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr, false, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache *  cache,
                                        bool                                           fuse_beta_sigmoid,
                                        const ggml_cuda_gated_delta_net_fused_gather * gather) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, fuse_beta_sigmoid, gather);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, false, nullptr);
}
