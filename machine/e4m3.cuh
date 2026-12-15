// FP8/BF16 paired projections with the same 4-part reduction as the
// two independent GEMVs. One half of each MMA computes the activation,
// the other half computes its multiplicative partner.
#pragma once
namespace ada89 {
template<bool high>
__device__ __forceinline__ u32 e4pair(u32 word) {
    // Each nibble with bit 3 set selects a signed broadcast byte.
    // A halfword becomes sx(x), with a complete copy of the sign.
    // Shift by four. Keep bits 10:4 (EEEE MMM) and bit 15 (sign).
    // Slots contain ordinary byte permutations until assemble.py installs
    // the required sign-extending operations. Do not run the allocation image.
    constexpr int index=high?0x2031:0x3120;
    u32 wide,scaled;
    asm("prmt.b32 %0,%1,0,%2;" : "=r"(wide) : "r"(word),"n"(index));
    const u32 bf=(wide<<4)&0x87f087f0u;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(scaled) : "r"(bf),"r"(0x7B807B80u),"r"(0x80008000u));
    return scaled;
}

extern "C" __global__ void ada89_e4m3_test(u32* out) {
    const u32 n=threadIdx.x+256*blockIdx.x;
    const u32 word=n|((65535u-n)<<16);
    out[n*2]=e4pair<false>(word);
    out[n*2+1]=e4pair<true>(word);
}

extern "C" __global__ void __launch_bounds__(128,4)
ada89_e4m3_gate(const u8* __restrict__ ga,const u8* __restrict__ up,
        const float* __restrict__ sg,const float* __restrict__ su,
        const u16* __restrict__ x,u16* __restrict__ out,int m) {
    count_call<8>();
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,t=lane&3,g=lane>>2;
    const int row=blockIdx.x*8;
    const int first=warp*512+t*16;
    const int base=(row+g)*2048+first;
    const u16* xp=x+(g<m?g:0)*2048+first;
    constexpr auto ev=l2::Evict::first;
    const auto pol=l2::policy<ev>();
    float d[4]{};
    auto fetch=[&](const u8* addr) {
        return l2::ld_stream_256b<ev>(addr,pol);
    };
#pragma unroll
    for(int j=0;j<8;j++){
        const uint4 a=fetch(ga+base+j*64);
        const uint4 b=fetch(up+base+j*64);
        const uint4 v=*reinterpret_cast<const uint4*>(xp+j*64);
        const uint4 z=*reinterpret_cast<const uint4*>(xp+j*64+8);
        const u32 aa[]={a.x,a.y,a.z,a.w};
        const u32 bb[]={b.x,b.y,b.z,b.w};
        const u32 xx[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
#pragma unroll
        for(int i=0;i<4;i++){
            const u32 a4[4]={e4pair<false>(aa[i]),e4pair<false>(bb[i]),e4pair<true>(aa[i]),e4pair<true>(bb[i])};
            mma_m16n8k16_f16(d,a4,xx[2*i],xx[2*i+1]);
        }
    }
    __shared__ float2 sm[4][64];
    sm[warp][lane]=make_float2(d[0],d[2]);
    sm[warp][lane+32]=make_float2(d[1],d[3]);
    __syncthreads();
    if(tid>=64)return;
    const int c=tid%8;
    const int n=tid/8;
    if(n>=m)return;
    const int idx=c*4+(n>>1)+(n&1)*32;
    float gate=0,other=0;
#pragma unroll
    for(int i=0;i<4;i++){
        const float2 v=sm[i][idx];
        gate+=v.x;other+=v.y;
    }
    const float gf=round_bf16(gate*__ldg(sg+row+c)),uf=round_bf16(other*__ldg(su+row+c));
    out[n*512+row+c]=f32_to_bf16_bits(silu_f32(gf)*uf);
}
// 2048 rows, 4096 input channels, 16 partial sums in the source order.
extern "C" __global__ void __launch_bounds__(512,1)
ada89_e4m3_output(const u8* __restrict__ w,const float* __restrict__ scales,
                  const u16* __restrict__ x,int m,u16* __restrict__ out) {
    count_call<9>();
    constexpr int K=4096,W=16,UN=2,rows=2048;
    constexpr int chunks=K/(W*64);
    static_assert(K==W*64*chunks && chunks%UN==0);
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
    const int row=blockIdx.x*16;
    const int first=warp*(K/W)+16*t;
    const u8* base=w+(row+g)*K+first;
    const u16* xp=x+(g<m?g:0)*K+first;
    constexpr auto ev=l2::Evict::first;
    const auto pol=l2::policy<ev>();
    float acc[4]{};
    auto fetch=[&](const u8* addr){
        return l2::ld_stream_256b<ev>(addr,pol);
    };
#pragma unroll UN
    for(int j=0;j<chunks;++j){
        const uint4 a=fetch(base+j*64);
        const uint4 b=fetch(base+8*K+j*64);
        const uint4 v0=*reinterpret_cast<const uint4*>(xp+64*j);
        const uint4 v1=*reinterpret_cast<const uint4*>(xp+64*j+8);
        const u32 aa[]={a.x,a.y,a.z,a.w};
        const u32 bb[]={b.x,b.y,b.z,b.w};
        const u32 xx[]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
#pragma unroll
        for(int s=0;s<4;s++){
            const u32 d[4]={e4pair<false>(aa[s]),e4pair<false>(bb[s]),e4pair<true>(aa[s]),e4pair<true>(bb[s])};
            mma_m16n8k16_f16(acc,d,xx[2*s],xx[2*s+1]);
        }
    }
    __shared__ float2 sm[W][64];
    sm[warp][lane]=make_float2(acc[0],acc[1]);
    sm[warp][lane+32]=make_float2(acc[2],acc[3]);
    __syncthreads();
    for(int i=tid;i<128;i+=W*32) {
        const int tok=i%8;
        const int rr=i/8;
        if(tok<m) {
            float a=0;
#pragma unroll
            for(int j=0;j<W;++j)a+=reinterpret_cast<float*>(sm[j])[rr*8+tok];
            const float f=a*__ldg(scales+row+rr);
            const int dest=tok*rows+row+rr;
            out[dest]=f32_to_bf16_bits(f);
        }
    }
}
}

