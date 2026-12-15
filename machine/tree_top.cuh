#pragma once
// Split tree selection into a parallel histogram and exact compaction.
// All storage fits in the existing scratch space for top-k selection.
namespace tree89 {
using U=uint32_t;
using L=uint64_t;
constexpr int nt=512;
constexpr int min_blocks=65536;
template<int bins>
__device__ __forceinline__ U bin(U x){
    constexpr int bits=bins==512?5:7;
    return U(min(bins-1,max(0,int(x>>(23-bits))-(124<<bits))));
}
template<int parts,int bins>
__global__ void __launch_bounds__(nt,2)
ada89_hist(const float* __restrict__ scores,const int64_t* __restrict__ pos,
           int cap,char* __restrict__ aux,U* __restrict__ done) {
    static_assert(parts*bins*sizeof(U)<=k_fused_aux_bytes_per_row && (bins==512||bins==2048));
    const int n=min(int(*pos>>2),cap);
    if(n<=min_blocks)return;
    const int tid=threadIdx.x,p=blockIdx.x,m=blockIdx.y;
    const int lane=tid&31,warp=tid>>5;
    auto* dest=reinterpret_cast<U*>(aux+m*k_fused_aux_bytes_per_row);
    const auto* row=scores+cap*m;
    const auto* words=reinterpret_cast<const uint4*>(row);
    __shared__ U hist[bins],warp_buf[16],meta[8];
#pragma unroll
    for(int i=0;i<bins/nt;++i)hist[tid+i*nt]=0;
    __syncthreads();
    U bottom=0;
    auto add=[&](U v){
        const U b=bin<bins>(v);
        if(b)atomicAdd(hist+b,1u);
        else ++bottom;
    };
#pragma unroll 4
    for(int j=nt*p+tid;j<n/4;j+=nt*parts){
        const uint4 x=__ldg(words+j);
        add(x.x);add(x.y);add(x.z);add(x.w);
    }
    if(!p && (n&3)>tid)add(__float_as_uint(row[(n&~3)+tid]));
    U low=__reduce_add_sync(0xffffffffu,bottom);
    if(!lane&&low)atomicAdd(hist,low);
    __syncthreads();
#pragma unroll
    for(int i=0;i<bins/nt;++i)__stcg(dest+p*bins+tid+i*nt,hist[tid+i*nt]);
    __syncthreads();
    if(!tid)meta[7]=atomic_add_acq_rel(done+m,1u);
    __syncthreads();
    if(meta[7]!=parts-1)return;
#pragma unroll
    for(int i=0;i<bins/nt;++i){
        U sum=0;
#pragma unroll
        for(int b=0;b<parts;++b)sum+=__ldcg(dest+b*bins+tid+i*nt);
        hist[tid+i*nt]=sum;
    }
    __syncthreads();
    find_hist_thresh_512<bins/nt>(hist,warp_buf,meta,512,tid,warp,lane);
    // The histogram is dead after thresholding. Reuse the same region.
    if(!tid){
        __stcg(reinterpret_cast<uint4*>(dest),make_uint4(meta[0],meta[1],meta[2],0));
        __stcg(reinterpret_cast<uint4*>(dest+4),make_uint4(0,0,0,0));
        // The original selector may immediately overwrite aux. Publish
        // the decision in its own per-row word, outside that region.
        __stcg(done+m,meta[2]);
    }
}

// Only refine the threshold bin when the full set of its scores fits
// in shared memory. Larger sets retain the complete reference selector.
template<int parts,int bins>
__device__ __forceinline__ bool collect(const float* __restrict__ scores,int n,int cap,
         char* __restrict__ aux,int* __restrict__ selected,int* __restrict__ counts,
         U* hist,U* warp_buf,U* meta,L* win,L* eq,U* executions) {
    static_assert((512+2048+16)*sizeof(L)<=k_fused_aux_bytes_per_row);
    const int tid=threadIdx.x,p=blockIdx.x,m=blockIdx.y;
    const int lane=tid&31,warp=tid>>5;
    auto* base=reinterpret_cast<U*>(aux+m*k_fused_aux_bytes_per_row);
    const uint4 thresh=__ldcg(reinterpret_cast<const uint4*>(base));
    // Large-tie rows take the original path before reading this shared workspace.
    int* out=selected+512*m;
    const float* row=scores+m*cap;
    if(!tid&&!p){
        if(counts)counts[m]=512;
        if(!m)atomicAdd(executions,1u);
    }
    const auto* words=reinterpret_cast<const uint4*>(row);
    auto* items=reinterpret_cast<L*>(base+32);
    auto emit=[&](U key,int i){
        const U b=bin<bins>(key);
        if(b<thresh.x)return;
        const U eqoffset=b==thresh.x ? 512 : 0;
        const U index=atomicAdd(base+(b==thresh.x?5:4),1u);
        __stcg(items+eqoffset+index,pack_score_block(key,i));
    };
#pragma unroll 2
    for(int j=nt*p+tid;j<n/4;j+=nt*parts){
        const uint4 x=__ldg(words+j);
        if(bin<bins>(max(max(x.x,x.y),max(x.z,x.w)))<thresh.x)continue;
        emit(x.x,4*j);emit(x.y,4*j+1);emit(x.z,4*j+2);emit(x.w,4*j+3);
    }
    if(!p&&(n&3)>tid)emit(__float_as_uint(row[(n&~3)+tid]),(n&~3)+tid);
    __syncthreads();
    if(!tid)meta[7]=atomic_add_acq_rel(base+6,1u);
    __syncthreads();
    if(meta[7]!=parts-1)return true;
    if(tid<thresh.y)win[tid]=__ldcg(items+tid);
    if(!tid){meta[3]=thresh.y;meta[4]=thresh.z;}
    for(int i=tid;i<thresh.z;i+=nt)eq[i]=__ldcg(items+512+i);
    __syncthreads();
    finish_cand_eq_512(eq,win,hist,warp_buf,meta,512,tid,warp,lane);
    finalize_topk_out_512(win,hist,out,512,512,false,tid);
    return true;
}
}

