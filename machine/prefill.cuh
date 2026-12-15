// Prompt-stage BF16 tensor tiles for packed Q8_0. Decode only the four
// pairs actually consumed by the current lane. Keep the same K progression,
// accumulation and SwiGLU as the CUDA reference. Two cp.async stages hide
// the next activation and weight loads behind arithmetic on this slice.
// Each thread requests just 16 bytes per copy. L2::128B is a prefetch
// hint for neighboring chunks in the row, never a larger shared write.
// Buffer capacity at M=128 is 32 KiB for inputs plus 16 KiB for codes.
#pragma once
namespace ada89 {
template<int K>
__device__ __forceinline__ void read_pairs(const u16* __restrict__ sm,float s,
                                            u32 (&out)[4]) {
#pragma unroll
    for(int part=0;part<2;part++){
        const auto* q=sm+part*2048;
        const u32 pair=u32(q[0])|(u32(q[4])<<16);
        decode(pair,s,out[2*part],out[2*part+1]);
    }
}

template<bool Up,int M>
__device__ __forceinline__ void prefill(
        const u8* __restrict__ w,const u16* __restrict__ x,u16* __restrict__ y,
        const int* __restrict__ tiles_n,const TileDesc* __restrict__ tiles,
        const int* __restrict__ map) {
    static_assert(M==32||M==128);
    constexpr int K=Up?2048:512;
    constexpr int Rows=Up?1024:2048;
    constexpr int Slice=64;
    constexpr int Stages=K/Slice;
    const int ti=blockIdx.y,ni=blockIdx.x;
    if(ti>=*tiles_n)return;
    count_call<3>();
    const auto plan=tiles[ti];
    const int pb=plan.pair_begin,n=plan.pairs,e=plan.expert;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,c=lane&3;
    const int row0=e*Rows+(Up?(ni*64+warp*8):(ni*128+warp*16))+g;
    const int row1=row0+(Up?512:8);
    __shared__ __align__(128) u16 stage[2][M*Slice];
    int input[M/32];
#pragma unroll
    for(int i=0;i<M/32;++i){
        const int r=(tid>>3)+i*32;
        input[i]=r>=n?0:Up?map[pb+r]:pb+r;
    }
    __shared__ __align__(128) u16 weight[2][128*32];
    // STAGE binds to these four LTC64B allocation markers per entry.
    // Post-assembly audit requires LTC128B with the same address and width.
    auto read_w=[](void* dest,const void* src){
        const u32 dst=smem_addr(dest);
        asm volatile("cp.async.cg.shared.global.L2::64B [%0], [%1], 16;" :: "r"(dst),"l"(src) : "memory");
    };
    auto transfer=[&](int ks){
        const int wr=tid>>1;
        const int wc=tid&1;
        const int row=e*Rows+(Up?(ni*64+(wr%64)+(wr/64)*512):(ni*128+wr));
        const auto* src=w+size_t(row)*(K+K/16)+(ks*2+wc)*16;
        u16* dest=weight[ks&1]+(wc*128+wr)*8;
        read_w(dest,src);
        read_w(dest+2048,src+K/2);
#pragma unroll
        for(int i=0;i<M/32;++i){
            const int r=(tid>>3)+i*32;
            const auto* src=x+size_t(input[i])*K+ks*Slice+(tid&7)*8;
            cp_async16(stage[ks&1]+swizzle_chunk<8>(r,tid&7),src,r<n?16:0);
        }
    };
    const u32 off=2*swizzle_chunk<8>(lane&15,lane>>4);
    const u32 base=smem_addr(stage[0]);
    float acc[M/16][2][4]={};
    auto scale=[&](int row,int ks){
        return __ldg(reinterpret_cast<const u32*>(w+size_t(row)*(K+K/16)+K)+ks);
    };
    transfer(0);cp_async_commit();
    u32 first=scale(row0,0),second=scale(row1,0);
#pragma unroll 1
    for(int ks=0;ks<Stages;ks++){
        const u32 now1=first,now2=second;
        if(ks+1<Stages){
            transfer(ks+1);
            first=scale(row0,ks+1);
            second=scale(row1,ks+1);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
#pragma unroll
        for(int sub=0;sub<2;sub++){
            u32 a[4],b[4];
            const int wi=sub*128+(Up?warp*8:warp*16)+g;
            const auto* ws=weight[ks&1]+wi*8+c;
            read_pairs<K>(ws,quant_f16_to_f32(u16(now1>>(16*sub))),a);
            read_pairs<K>(ws+(Up?64:8)*8,quant_f16_to_f32(u16(now2>>(16*sub))),b);
#pragma unroll
            for(int sk=0;sk<2;sk++){
                const u32 addr=base+(ks&1)*M*Slice*2+(off^((2*sub+sk)<<5));
#pragma unroll
                for(int i=0;i<M/16;i++){
                    // Unused activation slots are zero-filled by cp.async.
                    // The epilogue still checks every actual output row.
                    if((i&1)==0 && i*16>=n)break;
                    u32 frag[4];
                    ldmatrix_x4(frag,addr+i*16*Slice*2);
                    mma_m16n8k16_bf16(acc[i][0],frag,a[sk*2],a[sk*2+1]);
                    mma_m16n8k16_bf16(acc[i][1],frag,b[sk*2],b[sk*2+1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<M/16;i++){
        if(16*i>=n)break;
#pragma unroll
        for(int j=0;j<2;j++){
            const int r=16*i+g+8*j;
            if(r>=n)continue;
            if constexpr(Up){
                const int cl=ni*64+warp*8+2*c;
                const float a=swiglu_act<false>(acc[i][0][2*j],acc[i][1][2*j]);
                const float b=swiglu_act<false>(acc[i][0][2*j+1],acc[i][1][2*j+1]);
                *reinterpret_cast<u32*>(y+size_t(pb+r)*512+cl)=pack_bf16x2(a,b);
            }else{
                const size_t target=size_t(map[pb+r])*2048+ni*128+warp*16+2*c;
#pragma unroll
                for(int v=0;v<2;++v)
                    *reinterpret_cast<u32*>(y+target+v*8)=pack_bf16x2(acc[i][v][2*j],acc[i][v][2*j+1]);
            }
        }
    }
}
}
#define ADA_PREFILL(DIR,UP,M) \
extern "C" __global__ void __launch_bounds__(256,2) \
ada89_prefill_##DIR##_##M(const u8* w,const u16* x,u16* y,const int* n,const TileDesc* tiles,const int* map){ \
    ada89::prefill<UP,M>(w,x,y,n,tiles,map); \
}
ADA_PREFILL(up,true,32)
ADA_PREFILL(up,true,128)
ADA_PREFILL(down,false,32)
ADA_PREFILL(down,false,128)
#undef ADA_PREFILL
