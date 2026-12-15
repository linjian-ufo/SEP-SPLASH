// Sparse prefill with compressed K and V in separate warp-local buffers.
// The online softmax and final fold follow Seppia gqa_prefill.cu.
#pragma once
#include "kernels/attn/gqa_common.cuh"
// Derived from vendor/seppia/src/kernels/attn/gqa_prefill.cu.
// Only for 16 query heads, 2 KV heads, 256 columns, 512 blocks and
// 4:1 compression. BF16 values exist only in registers. Keep FP8 in
// shared memory so both K and V fit at the same time.
namespace ada89::fp8pf {
using namespace seppia::kernels::attn::detail;
constexpr int k_pf_nw=4;
constexpr int k_pf_dch=32;
using u32=uint32_t;
using u16=uint16_t;
using u8=uint8_t;

__device__ __forceinline__ void stage(u16* dest,const u8* src,int4 blocks,int g,int lane,
                                        bool tail,int first,int rest){
    const int s=lane>>4,c=lane&15;
    const int ids[4]={blocks.x,blocks.y,blocks.z,blocks.w};
#pragma unroll
    for(int j=0;j<8;j++){
        const int r=2*j+s;
        const int b=ids[j>>1];
        const bool valid=tail?r<rest:b>=0;
        const int tok=tail?first+r:b*4+r%4;
        const int off=((valid?tok:0)*2+g)*256+c*16;
        cp_async16(dest+swizzle_chunk<16>(r,c),src+off,valid?16:0);
    }
    cp_async_commit();
}

__device__ __forceinline__ int4 read_ids(const int4* src,int it){
    return it<32?__ldg(src+it*4):make_int4(-1,-1,-1,-1);
}

__device__ __forceinline__ void dot_k(float (&s)[4],const u16* q,const u16* k,
                                                   int d,int lane,int gid,int t4){
    const auto* a=k+swizzle_chunk<16>(gid,d)+t4;
    const auto* b=a+8*128;
    u32 k4[4]={fp8x::e4m3x2_to_bf16x2(a[0]),fp8x::e4m3x2_to_bf16x2(b[0]),
               fp8x::e4m3x2_to_bf16x2(a[4]),fp8x::e4m3x2_to_bf16x2(b[4])};
    u32 q2[2];
    ldmatrix_x2(q2,q+swizzle_chunk<32>(lane&7,2*d+((lane>>3)&1)));
    mma_m16n8k16_f16(s,k4,q2[0],q2[1]);
}
__device__ __forceinline__ void dot_v(float (&o)[4],u32 a,u32 b,u32 lo,u32 hi){
    const auto r=__byte_perm(a,0,0x3120),t=__byte_perm(b,0,0x3120);
    u32 v4[4]={fp8x::e4m3x2_to_bf16x2(r),fp8x::e4m3x2_to_bf16x2(r>>16),
               fp8x::e4m3x2_to_bf16x2(t),fp8x::e4m3x2_to_bf16x2(t>>16)};
    mma_m16n8k16_f16(o,v4,lo,hi);
}

extern "C" __global__ void __launch_bounds__(128,2)
ada89_attn_fp8(const uint16_t* __restrict__ q,const uint16_t* __restrict__ gate,
       int gate_head_stride,int gate_row_stride,const u8* __restrict__ keys,
       const u8* __restrict__ vals,int qi_offset,int pos0,const int32_t* __restrict__ blocks,
       float scale_log2e,uint16_t* __restrict__ out) {
    ::ada89::count_call<12>();
    __shared__ __align__(128) uint16_t s_q[8*256];
    __shared__ __align__(128) uint16_t s_kv[4*16*256];
    const int qi=qi_offset+int(blockIdx.x),g=int(blockIdx.y);
    constexpr int q_heads=16,gqa=8,qg=0;
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31,gid=lane>>2,t4=lane&3;
#pragma unroll
    for(int j=0;j<2;j++){
        const int r=warp+4*j;
        cp_async16(s_q+swizzle_chunk<32>(r,lane),q+(qi*16+g*8+r)*256+lane*8);
    }
    cp_async_commit();
    const auto* ids=reinterpret_cast<const int4*>(blocks)+qi*128+warp;
    const int end=pos0+qi+1,remaining=end&3,tail_start=end-remaining;
    const int steps=32+int(!warp&&remaining);
    auto* sk=s_kv+warp*4096;
    auto* sv=sk+2048;
    int4 cur=read_ids(ids,0);
    stage(sk,keys,cur,g,lane,false,0,0);
    stage(sv,vals,cur,g,lane,false,0,0);
    cp_async_wait<2>();__syncthreads();
    float o[16][4]{};
    float m0=-INFINITY,m1=-INFINITY,l0=0.f,l1=0.f;
#pragma unroll 1
    for(int it=0;it<steps;it++){
        const bool tail=it==32;
        int4 next=read_ids(ids,it+1);
        const bool v0=tail?gid<remaining:(gid<4?cur.x:cur.y)>=0;
        const bool v1=tail?false:(gid<4?cur.z:cur.w)>=0;
        cp_async_wait<1>();__syncwarp();
        float s[4]{};
#pragma unroll
        for(int d=0;d<16;d++)dot_k(s,s_q,sk,d,lane,gid,t4);
        s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
        s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
        s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
        s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

        float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
        float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

        const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
        const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
        const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
        const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
        m0 = rm0;
        m1 = rm1;
        // Separate the multiply and the later probability sum. The
        // reference rounds twice. Do not let ptxas contract them.
        l0 = __fmul_rn(l0,a0);
        l1 = __fmul_rn(l1,a1);
        if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                o[dt][0] *= a0;
                o[dt][2] *= a0;
                o[dt][1] *= a1;
                o[dt][3] *= a1;
            }
        }

        const float p0 = ex2_approx_ftz(s[0] - mref0);
        const float p1 = ex2_approx_ftz(s[1] - mref1);
        const float p2 = ex2_approx_ftz(s[2] - mref0);
        const float p3 = ex2_approx_ftz(s[3] - mref1);
        l0 += p0 + p2;
        l1 += p1 + p3;
        const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0, p1));
        const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2, p3));


        cp_async_wait<0>();
        __syncwarp();
        if(it+1<steps)stage(sk,keys,next,g,lane,it==31,tail_start,remaining);
#pragma unroll
        // The transposed packed rows put adjacent columns at 2*gid
        // and 2*gid+1. Undo this permutation at the final shared store.
        for(int d=0;d<8;d++){
            u32 raw[4];
            ldmatrix_x4_trans(raw,sv+swizzle_chunk<16>(lane&15,2*d+(lane>>4)));
            dot_v(o[2*d],raw[0],raw[1],pb0,pb1);
            dot_v(o[2*d+1],raw[2],raw[3],pb0,pb1);
        }
        __syncwarp();
        if(it+1<steps)stage(sv,vals,next,g,lane,it==31,tail_start,remaining);
        cur=next;
    }
    cp_async_wait<0>();
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(s_q);
    auto* const s_l = s_m + k_pf_nw * 8;
    auto* const s_o = reinterpret_cast<float*>(s_kv);
    if (gid == 0) {
        s_m[warp * 8 + t4 * 2 + 0] = m0;
        s_m[warp * 8 + t4 * 2 + 1] = m1;
        s_l[warp * 8 + t4 * 2 + 0] = l0;
        s_l[warp * 8 + t4 * 2 + 1] = l1;
    }
    float* const s_o_w = s_o + warp * 8 * k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + 2*gid] = o[dt][0];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + 2*gid] = o[dt][1];
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + 2*gid + 1] = o[dt][2];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + 2*gid + 1] = o[dt][3];
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int r = warp * 2 + sub;
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) continue;

        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) m_all = fmaxf(m_all, s_m[w * 8 + r]);

        float l_all = 0.0f;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) {
            const float mw = s_m[w * 8 + r];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            l_all += s_l[w * 8 + r] * aw;
            const float* const pw = s_o + (w * 8 + r) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            o0[0] = fmaf(aw, f0.x, o0[0]);
            o0[1] = fmaf(aw, f0.y, o0[1]);
            o0[2] = fmaf(aw, f0.z, o0[2]);
            o0[3] = fmaf(aw, f0.w, o0[3]);
            o1[0] = fmaf(aw, f1.x, o1[0]);
            o1[1] = fmaf(aw, f1.y, o1[1]);
            o1[2] = fmaf(aw, f1.z, o1[2]);
            o1[3] = fmaf(aw, f1.w, o1[3]);
        }

        const float inv_l = l_all > 0.0f ? __fdividef(1.0f, l_all) : 0.0f;
        const int hq = g * gqa + q_local;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<false>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    }
}


} // namespace fp8pf
