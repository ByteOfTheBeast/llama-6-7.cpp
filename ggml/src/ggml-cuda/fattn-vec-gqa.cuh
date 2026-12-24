#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"

// GQA-batched vector kernel for flash attention decode on GPUs without tensor cores
// (Pascal sm_60 / sm_61 / sm_62).
//
// The regular flash_attn_ext_vec kernel processes one query head per block, so for GQA models the
// K/V rows of one KV head are loaded from DRAM once per query head (gqa_ratio times). On Pascal the
// L2 cache (4 MB) is far too small to absorb the duplication for the KV slices used in long-context
// decode, so the extra loads go to DRAM.
//
// This kernel processes G query heads that share one KV head per block: each K/V row fragment is
// loaded once and reused for all G dot products. The online softmax, the per-head ALiBi slopes, the
// sinks and the KV-chunk fixup (flash_attn_combine_results) are unchanged from the regular vec
// kernel, so the results match the per-head kernel (for int8 K the arithmetic order is identical,
// for f16 K the KQ sum is re-associated by ~1 ulp).
//
// Only decode-like shapes are routed here (single query column, no logit softcap); the regular vec
// kernel is used as the fallback.

// G == number of query heads (of one KV head group) handled per block
template<int D, int ncols, int G, ggml_type type_K, ggml_type type_V>
__launch_bounds__(128, 1)
static __global__ void flash_attn_ext_vec_gqa(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
    ggml_cuda_pdl_lc();

    // The body predates the s01/s11/... rename and still spells the strides nb*.
    const int32_t nb01 = s01, nb02 = s02, nb03 = s03;
    const int32_t nb11 = s11, nb12 = s12; const int64_t nb13 = s13;
    const int32_t nb21 = s21, nb22 = s22; const int64_t nb23 = s23;
    const int32_t nb31 = s31; const int64_t nb32 = s32, nb33 = s33;

    const float2 * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char   * GGML_CUDA_RESTRICT K        = K_ptr;
    const char   * GGML_CUDA_RESTRICT V        = V_ptr;
    const half   * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int    * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float        * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2       * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int nthreads    = 128;
    constexpr int nthreads_KQ = D/4 < 32 ? D/4 : 32;
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb : (D/4 < 32 ? D/4 : 32);

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_KQ");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    constexpr bool Q_q8_1 = type_K != GGML_TYPE_F16 && type_K != GGML_TYPE_BF16;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    constexpr int ne_G = G*ncols; // virtual columns: G query heads x ncols token columns

    const int ic0 = blockIdx.x * ncols; // Index of the first Q/QKV token column to work on.

    const int sequence = blockIdx.z / (ne02/G);
    const int head0 = blockIdx.z*G - sequence*ne02; // first query head of this group
    const int gqa_ratio = ne02 / ne12;
    static_assert(ncols == 1, "the GQA kernel only handles one token column per block");
    // the dispatch only routes here when gqa_ratio % G == 0

    Q += nb03*sequence + nb02*head0 + nb01*ic0;
    K += nb13*sequence + nb12*(head0 / gqa_ratio);
    V += nb23*sequence + nb22*(head0 / gqa_ratio);

    const half * maskh  = mask ? (const half *) (mask + nb33*(sequence % ne33) + nb31*ic0) : nullptr;

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = ne_G*D;
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
    __shared__ float KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine]; // post-exp KQ + Q scratch during init

    float KQ_max[ne_G];
    float KQ_sum[ne_G];
#pragma unroll
    for (int j = 0; j < ne_G; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // ALiBi slope per virtual column (depends on the query head, not on the token column):
    float slope[ne_G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float slope_h = get_alibi_slope(max_bias, head0 + h, n_head_log2, m0, m1);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            slope[h*ncols + j] = slope_h;
        }
    }

#ifdef V_DOT2_F32_F16_AVAILABLE
    half2 Q_reg[ne_G][(D/2)/nthreads_KQ];
#else
    __align__(16) float2 Q_reg[ne_G][(D/2)/nthreads_KQ] = {{{0.0f, 0.0f}}};
#endif // V_DOT2_F32_F16_AVAILABLE
    int    Q_i32[ne_G][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[ne_G][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
        // Convert the G*ncols Q vectors to q8_1, stored in registers via the KQ shared-memory scratch:
#pragma unroll
        for (int j0 = 0; j0 < ne_G; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ne_G && j >= ne_G) {
                break;
            }

            const int h = j / ncols;
            const int c = j % ncols;

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*nthreads];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols > 1 && ic0 + c >= int(ne01.z)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;

                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + h*nb02 + c*nb01);
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < ne_G; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*nthreads];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

                Q_i32[j][i0/nthreads_KQ] = tmp_q_i32[i];
                Q_ds[j][i0/nthreads_KQ]  = tmp_q_ds[i/QI8_1];
            }
        }

        __syncthreads();
    } else {
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#endif // V_DOT2_F32_F16_AVAILABLE
#pragma unroll
        for (int j = 0; j < ne_G; ++j) {
            const int h = j / ncols;
            const int c = j % ncols;

            const float2 * Q_j = (const float2 *) (Q + h*nb02 + c*nb01);
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;

                __align__(16) float2 tmp[cpy_ne] = {{0.0f, 0.0f}};
                if (ncols == 1 || ic0 + c < int(ne01.z)) {
                    ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0/nthreads_KQ + i1] =
#ifdef V_DOT2_F32_F16_AVAILABLE
                        make_half2(tmp[i1].x, tmp[i1].y);
#else
                        tmp[i1];
#endif // V_DOT2_F32_F16_AVAILABLE
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
#ifdef V_DOT2_F32_F16_AVAILABLE
                Q_reg[j][k] *= scale_h2;
#else
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
#endif // V_DOT2_F32_F16_AVAILABLE
            }
        }
    }

    // VKQ accumulators for the VKQ matrix multiplication:
#ifdef V_DOT2_F32_F16_AVAILABLE
    __align__(16) half2  VKQ[ne_G][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
#else
    __align__(16) float2 VKQ[ne_G][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
#endif // V_DOT2_F32_F16_AVAILABLE

    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    K     += blockIdx.y*nthreads * nb11;
    V     += blockIdx.y*nthreads * nb21;
    maskh += blockIdx.y*nthreads;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             // Increment pointers after each loop:
             K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21, maskh += gridDim.y*nthreads) {

        // Calculate the KQ tiles and keep track of the new maximum KQ values.
        // Each K row fragment is loaded once and dotted with all G*ncols Q vectors.
        float KQ_reg[ne_G];
        float KQ_max_new[ne_G];
#pragma unroll
        for (int j = 0; j < ne_G; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

        const int t_KQ = (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

        if constexpr (type_K == GGML_TYPE_Q8_0) {
            constexpr int nfrag = 1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ); // int fragments per lane
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

                const block_q8_0 * K_q8_0 = (const block_q8_0 *) (K + i_KQ*nb11);

                int v[nfrag];
                float K_d[nfrag];
#pragma unroll
                for (int f = 0; f < nfrag; ++f) {
                    const int k_KQ = t_KQ + f*nthreads_KQ; // int index of the lane's K fragment in the row
                    const int ib  = k_KQ / QI8_0;
                    const int iqs = k_KQ % QI8_0;
                    ggml_cuda_memcpy_1<sizeof(int), 2>(&v[f], K_q8_0[ib].qs + 4*iqs);
                    K_d[f] = K_q8_0[ib].d;
                }

#pragma unroll
                for (int j = 0; j < ne_G; ++j) {
                    float sum = 0.0f;
#pragma unroll
                    for (int f = 0; f < nfrag; ++f) {
                        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v[f], &Q_i32[j][f], K_d[f], Q_ds[j][f].x);
                    }

                    sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (mask && (ncols == 1 || ic0 + j % ncols < int(ne01.z))) {
                        sum += slope[j]*__half2float(maskh[(j % ncols)*ne11 + i_KQ]);
                    }

                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                    if (t_KQ == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            }
        } else if constexpr (type_K == GGML_TYPE_F16) {
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

                const half2 * K_h2 = (const half2 *) (K + i_KQ*nb11);
#pragma unroll
                for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads_KQ*cpy_ne) {
                    __align__(8) half2 tmp_h2[cpy_ne];
                    ggml_cuda_memcpy_1<cpy_nb>(tmp_h2, K_h2 + k_KQ_0 + t_KQ*cpy_ne);

                    float2 tmp_f2[cpy_ne];
#pragma unroll
                    for (int k1 = 0; k1 < cpy_ne; ++k1) {
                        tmp_f2[k1] = __half22float2(tmp_h2[k1]);
                    }

#pragma unroll
                    for (int j = 0; j < ne_G; ++j) {
                        float sum = 0.0f;
#pragma unroll
                        for (int k1 = 0; k1 < cpy_ne; ++k1) {
                            sum = ggml_cuda_mad(sum, tmp_f2[k1], Q_reg[j][k_KQ_0/nthreads_KQ + k1]);
                        }

                        sum = warp_reduce_sum<nthreads_KQ>(sum);

                        if (mask && (ncols == 1 || ic0 + j % ncols < int(ne01.z))) {
                            sum += slope[j]*__half2float(maskh[(j % ncols)*ne11 + i_KQ]);
                        }

                        KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                        if (t_KQ == uint32_t(i_KQ_0)) {
                            KQ_reg[j] = sum;
                        }
                    }
                }
            }
        } else {
            // Fallback for the other quantized K types (q4_0, q4_1, q5_0, q5_1, bf16):
            // the per-column dot reloads the K row from L1 for every column.
            constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ>();
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
                const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

#pragma unroll
                for (int j = 0; j < ne_G; ++j) {
                    float sum = vec_dot_KQ(K + i_KQ*nb11, Q_reg[j], Q_i32[j], Q_ds[j]);

                    sum = warp_reduce_sum<nthreads_KQ>(sum);

                    if (mask && (ncols == 1 || ic0 + j % ncols < int(ne01.z))) {
                        sum += slope[j]*__half2float(maskh[(j % ncols)*ne11 + i_KQ]);
                    }

                    KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                    if (t_KQ == uint32_t(i_KQ_0)) {
                        KQ_reg[j] = sum;
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ne_G; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

        ggml_cuda_syncwarp();

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);

#ifdef V_DOT2_F32_F16_AVAILABLE
            half2 KQ_k_h2[ne_G];
#pragma unroll
            for (int j = 0; j < ne_G; ++j) {
                KQ_k_h2[j] = __half2half2(KQ[j*nthreads + k]);
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V + k*nb21, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V + k*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ne_G; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k_h2[j];
                    }
                }
            }
#else
            float KQ_k[ne_G];
#pragma unroll
            for (int j = 0; j < ne_G; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                float2 tmp[V_rows_per_thread/2];
                dequantize_V(V + k*nb21, tmp,
                    2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ne_G; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                    }
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int j0 = 0; j0 < ne_G; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j >= ne_G) {
                break;
            }

            const int h = j / ncols;
            const float sink = ((const float *) sinks)[head0 + h];

            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    __shared__ float KQ_max_shared[ne_G][WARP_SIZE];
    __shared__ float KQ_sum_shared[ne_G][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ne_G; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ne_G; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ne_G; ++j_VKQ) {
        const int h = j_VKQ / ncols;
        const int c = j_VKQ % ncols;

        if (ncols > 1 && ic0 + c >= int(ne01.z)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

        float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }

#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
        }
#else
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
        }
#endif // V_DOT2_F32_F16_AVAILABLE

        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);

#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if (gridDim.y == 1) {
                    dst_val /= KQ_sum[j_VKQ];
                }
                dst[(((sequence*int(ne01.z) + ic0 + c)*ne02 + head0 + h)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
            }
        }

        if (j_VKQ < ne_G-1) {
            __syncthreads();
        }
    }

    if (gridDim.y != 1 && tid < ne_G && (ncols == 1 || ic0 + tid % ncols < int(ne01.z))) {
        const int h = tid / ncols;
        const int c = tid % ncols;
        dst_meta[((sequence*int(ne01.z) + ic0 + c)*ne02 + head0 + h)*gridDim.y + blockIdx.y] = make_float2(KQ_max[tid], KQ_sum[tid]);
    }
}

template <int D, int G, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_gqa_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    // The GQA kernel does not implement logit softcap, indexed bias or a per-row
    // KV list; the dispatch only routes to it when none of those are in use.
    GGML_ASSERT(logit_softcap == 0.0f);
    GGML_ASSERT(!ggml_flash_attn_ext_bias_is_indexed(dst));
    GGML_ASSERT(Q->ne[1] == 1); // decode only for now

    constexpr int ncols_per_block = 1;
    constexpr int nbatch_fa = 128; // number of KV rows per block, == nthreads of the kernel
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec_gqa<D, ncols_per_block, G, type_K, type_V>;
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;
    launch_fattn<D, ncols_per_block, G, char, char>(ctx, dst, fattn_kernel, 4, nbytes_shared, nbatch_fa, need_f16_K, need_f16_V, false, false);
}

#define DECL_FATTN_VEC_GQA_CASE(D, G, type_K, type_V) \
    template void ggml_cuda_flash_attn_ext_vec_gqa_case<D, G, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)
