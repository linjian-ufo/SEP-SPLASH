// 2048x512 split IQ4_XS gate + up for a top-8 expert layer.
// Derived from Seppia kernels/moe/up.cu (see vendor/seppia/LICENSE).
// Keep GGUF bytes intact. Pair activations in shared memory before the
// dot loop, then decode 8 IQ4 groups with signed PRMT and byte sums.
#pragma once
namespace ada89::iq4 {
// For each 4-bit selector, negative entries have (byte-127) in [2,119].
// All LUT bytes are positive. PRMT sign replication always gives 0.
// Adding the 3 packed terms stays below 256 in every byte, with no carry.
__device__ __forceinline__ uint32_t permute(uint32_t a,uint32_t b,uint32_t idx){
    uint32_t x;
    asm("prmt.b32 %0,%1,%2,%3;":"=r"(x):"r"(a),"r"(b),"r"(idx));
    return x;
}
__device__ __forceinline__ int fast_lut(uint32_t selector){
    return int(permute(0x402e1902,0x776b5e50,selector)
             + permute(0x26190d01,0x71594535,selector^0x8888)
             + permute(0x7f7f7f7f,0x7f7f7f7f,selector));
}

struct DecodedHalfRow {
    int32_t w[8];
    float d;
};

__device__ __forceinline__ DecodedHalfRow decode_sb_lane(const uint32_t* sw, int sb, int l8) {
    DecodedHalfRow dec{};
    const uint32_t* blk = sw + sb * 34;
    const uint32_t hx = blk[0];
    const uint32_t hy = blk[1];
    const float d = quant_f16_to_f32(static_cast<uint16_t>(hx & 0xFFFFu));
    const uint32_t sh = hx >> 16;
    const int ls =
        static_cast<int>(((hy >> (4 * l8)) & 0x0Fu) | (((sh >> (2 * l8)) & 3u) << 4));
    dec.d = d * static_cast<float>(ls - 32);
    const uint2 q01 = *reinterpret_cast<const uint2*>(blk + 2 + 4 * l8);
    const uint2 q23 = *reinterpret_cast<const uint2*>(blk + 2 + 4 * l8 + 2);
    dec.w[0] = fast_lut(q01.x);
    dec.w[1] = fast_lut(q01.x>>16);
    dec.w[2] = fast_lut(q01.y);
    dec.w[3] = fast_lut(q01.y>>16);
    dec.w[4] = fast_lut(q23.x);
    dec.w[5] = fast_lut(q23.x>>16);
    dec.w[6] = fast_lut(q23.y);
    dec.w[7] = fast_lut(q23.y>>16);
    return dec;
}
__device__ __forceinline__ float dot_half_lane(const DecodedHalfRow& dec, int4 xlo, int4 xhi, float xd) {
    int dp = __dp4a(dec.w[0], xlo.x, 0);
    dp = __dp4a(dec.w[1], xlo.y, dp);
    dp = __dp4a(dec.w[2], xlo.z, dp);
    dp = __dp4a(dec.w[3], xlo.w, dp);
    dp = __dp4a(dec.w[4], xhi.x, dp);
    dp = __dp4a(dec.w[5], xhi.y, dp);
    dp = __dp4a(dec.w[6], xhi.z, dp);
    dp = __dp4a(dec.w[7], xhi.w, dp);
    return (dec.d * xd) * static_cast<float>(dp);
}

constexpr int warps = 18;
extern "C" __global__ void __launch_bounds__(warps * 32, 2)
ada89_iq4_up(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
             const uint8_t* __restrict__ w, int m, uint16_t* __restrict__ out) {
    count_call<6>();
    constexpr int kH=2048,kI=512,kExperts=256;
    constexpr auto E=l2::Evict::first;
    constexpr int k_warps=warps;
    constexpr int k_blocks=kH/32;
    constexpr std::size_t k_rb=expert_row_bytes(ExpertFormat::iq4_xs,kH);
    constexpr int k_sw_words = static_cast<int>(k_rb / 4);
    constexpr int k_full_passes = static_cast<int>(k_rb / 512);
    constexpr int k_tail = static_cast<int>((k_rb % 512) / 16);

    __shared__ int4 q_qs[k_max_m][132];
    __shared__ float q_d[k_max_m][k_blocks];
    alignas(16) __shared__ uint32_t s_w[k_warps][k_sw_words];
    __shared__ float s_gate[k_warps][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ int nuniq;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb_a = lane >> 3;
    const int sb_b = 4 + sb_a;
    const int l8 = lane & 7;

    if (warp == 0) {
        auto* first_lo_slot = reinterpret_cast<uint8_t*>(s_w[0]);
        auto* hi_for_lo = reinterpret_cast<uint32_t*>(s_w[1]);
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
    }
    __syncthreads();

    const int total_tasks = nuniq * kI;
    const int ncta = static_cast<int>(gridDim.x);
    const int cid = static_cast<int>(blockIdx.x);
    const int stride = ncta * k_warps;

    auto task_for_round = [&](int base) -> int {
        const int rem = total_tasks - base;
        if (rem >= stride) return base + cid * k_warps + warp;
        const int per_cta = rem / ncta;
        const int extra = rem - per_cta * ncta;
        const int cta_cnt = per_cta + (cid < extra ? 1 : 0);
        if (warp >= cta_cnt) return total_tasks;
        return base + cid * per_cta + (cid < extra ? cid : extra) + warp;
    };

    auto cp_async_row = [&](std::size_t row_idx) {
        const uint64_t pol = l2::policy<E>();
        const uint8_t* src_ptr = w + row_idx * k_rb;
        uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(s_w[warp]);
#pragma unroll
        for (int pass = 0; pass < k_full_passes; ++pass) {
            const int off = pass * 512 + lane * 16;
            l2::cp_async16<E>(dst_ptr + off, src_ptr + off, pol);
        }
        if constexpr (k_tail > 0) {
            if (lane < k_tail) {
                const int off = k_full_passes * 512 + lane * 16;
                l2::cp_async16<E>(dst_ptr + off, src_ptr + off, pol);
            }
        }
        cp_async_commit();
    };
    auto gate_row = [&](int task) -> std::size_t {
        const int u = task / kI;
        const int col = task - u * kI;
        const std::size_t ebase = static_cast<std::size_t>(uexp[u]) * (2 * kI);
        return ebase + col;
    };

    int task = task_for_round(0);
    if (task < total_tasks) {
        cp_async_row(gate_row(task));
    }

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = m * k_blocks;
        for (int bi = grp; bi < total; bi += k_warps * 8) {
            const int mi = bi / k_blocks;
            const int b = bi - mi * k_blocks;
            const uint4 v = load_ro_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
            __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                        __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
            vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                     __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
            const float2 fm = __bfloat1622float2(vm);
            float amax = fmaxf(fm.x, fm.y);
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
            const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
            // Each IQ4 source byte holds two selectors 16 positions apart.
            // Arrange activations accordingly once per CTA instead of shuffling every weight.
            const int32_t peer0=__shfl_xor_sync(gmask,q0,2);
            const int32_t peer1=__shfl_xor_sync(gmask,q1,2);
            if(t<2)q_qs[mi][t*68+b]=make_int4(__byte_perm(q0,peer0,0x5140),__byte_perm(q0,peer0,0x7362),
                                                __byte_perm(q1,peer1,0x5140),__byte_perm(q1,peer1,0x7362));
            if (t == 0) q_d[mi][b] = d;
        }
    }
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    for (int base = 0; task < total_tasks; base += stride) {
        const int u = task / kI;
        const int col = task - u * kI;
        const std::size_t ebase = static_cast<std::size_t>(uexp[u]) * (2 * kI);
        const std::size_t ur = ebase + kI + col;
        const uint64_t mask = umask[u];

        cp_async_wait<0>();
        __syncwarp();
        const DecodedHalfRow ga = decode_sb_lane(s_w[warp], sb_a, l8);
        const DecodedHalfRow gb = decode_sb_lane(s_w[warp], sb_b, l8);
        __syncwarp();
        cp_async_row(ur);

        uint64_t m_rem = mask;
        while (m_rem != 0ull) {
            const int mi = (__ffsll(static_cast<long long>(m_rem)) - 1) >> 3;
            m_rem &= ~(0xFFull << (8 * mi));
            float acc = dot_half_lane(ga, q_qs[mi][lane], q_qs[mi][68 + lane],
                                             q_d[mi][lane]);
            acc += dot_half_lane(gb, q_qs[mi][32 + lane], q_qs[mi][100 + lane],
                                        q_d[mi][32 + lane]);
            const float dg = warp_sum(acc);
            if (lane == 0) s_gate[warp][mi] = dg;
        }

        cp_async_wait<0>();
        __syncwarp();
        const DecodedHalfRow ua = decode_sb_lane(s_w[warp], sb_a, l8);
        const DecodedHalfRow ub = decode_sb_lane(s_w[warp], sb_b, l8);
        __syncwarp();
        const int next_base = base + stride;
        const int next_task = (next_base < total_tasks) ? task_for_round(next_base) : total_tasks;
        if (next_task < total_tasks) {
            cp_async_row(gate_row(next_task));
        }

        m_rem = mask;
        while (m_rem != 0ull) {
            const int mi = (__ffsll(static_cast<long long>(m_rem)) - 1) >> 3;
            m_rem &= ~(0xFFull << (8 * mi));
            float acc = dot_half_lane(ua, q_qs[mi][lane], q_qs[mi][68 + lane],
                                             q_d[mi][lane]);
            acc += dot_half_lane(ub, q_qs[mi][32 + lane], q_qs[mi][100 + lane],
                                        q_d[mi][32 + lane]);
            const float du = warp_sum(acc);
            if (lane == 0) {
                const uint16_t bits =
                    f32_to_bf16_bits(swiglu_act<false>(s_gate[warp][mi], du));
                uint32_t km = static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
        task = next_task;
    }
}
} // namespace ada89::iq4
