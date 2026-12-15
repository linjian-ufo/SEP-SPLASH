// Included in qsa_indexer.cu immediately after the Seppia radix helpers.
// Only for aligned, causal, 4:1 prefill with exactly 512 selected blocks.
// Scores are canonical nonnegative FP32. Their integer bit patterns sort
// monotonically. The exponent plus seven mantissa bits give an initial
// bin with no scan for the row maximum. Clamp outliers to the end bins.
// Bins NEVER decide a tie. Keep all 32 bits of each candidate, and the
// complemented block index as the same tie breaker as the reference.
#pragma once
__device__ __forceinline__ uint32_t ada89_bin(uint32_t key){
    return uint32_t(min(2047,max(0,int(key>>16)-(124<<7))));
}

__global__ void __launch_bounds__(512,2)
ada89_top(const float* __restrict__ scores,int start,int cap,
          int32_t* __restrict__ selected,int32_t* __restrict__ counts,unsigned* executions){
    static_assert(k_qsa_max_top_blocks==512 && k_topk_hist_bins==2048 &&
                  k_topk_smem_eq_cap==2048 && k_fused_topk_nt==512);
    __shared__ uint32_t hist[2048];
    __shared__ uint64_t top_items[512];
    __shared__ uint64_t cand_eq[2048];
    __shared__ uint32_t warp_buf[16];
    __shared__ uint32_t meta[8];
    const int mi=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    if(!mi&&!tid)atomicAdd(executions,1u);
    const float* row=scores+mi*cap;
    const int n=min(cap,(start+mi+1)/4),q=n>>2;
    const auto* words=reinterpret_cast<const uint4*>(row);
    constexpr int k=512;
    *reinterpret_cast<uint4*>(hist+tid*4)=make_uint4(0,0,0,0);
    if(!tid&&counts)counts[mi]=k;
    __syncthreads();
    uint32_t bottom=0;
    auto add=[&](uint32_t key){
        uint32_t b=ada89_bin(key);
        if(b==0)++bottom;
        else atomicAdd(hist+b,1u);
    };
#pragma unroll 4
    for(int j=tid;j<q;j+=512){
        const uint4 x=__ldg(words+j);
        add(x.x);add(x.y);add(x.z);add(x.w);
    }
    if(q*4+tid<n)add(__float_as_uint(row[q*4+tid]));
    const int count=__reduce_add_sync(0xffffffffu,bottom);
    if(!lane&&count)atomicAdd(hist,uint32_t(count));
    __syncthreads();
    find_hist_thresh_512<4>(hist,warp_buf,meta,k,tid,warp,lane);
    const uint32_t tb=meta[0];
    if(meta[2]>2048){
        // The threshold bucket is too large for shared memory. Reselect
        // the original row using all score and index bits.
        radix_select_slice_512(row,0,n,k,hist,top_items,warp_buf,meta,tid,warp,lane);
    }else{
        // Strict winners < k. The exact histogram bounds equal-bin writes.
        auto emit=[&](uint32_t key,int ix){
            const uint32_t b=ada89_bin(key);
            const auto v=pack_score_block(key,ix);
            if(b>tb)top_items[atomicAdd(meta+3,1u)]=v;
            if(b==tb)cand_eq[atomicAdd(meta+4,1u)]=v;
        };
#pragma unroll 2
        for(int j=tid;j<q;j+=512){
            const uint4 v=__ldg(words+j);
            uint32_t top=max(max(v.x,v.y),max(v.z,v.w));
            if(ada89_bin(top)<tb)continue;
            emit(v.x,j*4);emit(v.y,j*4+1);emit(v.z,j*4+2);emit(v.w,j*4+3);
        }
        if(4*q+tid<n)emit(__float_as_uint(row[4*q+tid]),4*q+tid);
        __syncthreads();
        finish_cand_eq_512(cand_eq,top_items,hist,warp_buf,meta,k,tid,warp,lane);
    }
    finalize_topk_out_512(top_items,hist,selected+k*mi,k,k,true,tid);
}
