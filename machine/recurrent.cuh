// Aligned, full 32-token WY scan for 16 key and 32 value heads.
// Included by vendor/seppia/src/kernels/gdn/prefill.cu in its local
// namespace. Derived from Seppia's scan. Keep the split-F16 arithmetic,
// FP32 state order and original output functions. Prefetch the next QKV
// tile in registers while the current state is evaluated.
#pragma once
__global__ void __launch_bounds__(128,2)
ada89_recurrent(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                const __nv_bfloat16* __restrict__ v, const ChunkWy* __restrict__ wy_buf,
                const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                int num_chunks, unsigned* counter) {
    if ((threadIdx.x|blockIdx.x|blockIdx.y)==0) atomicAdd(counter,1u);
    constexpr int q_stride=8192, k_stride=8192, v_stride=8192, v_heads=32;
    static_assert(sizeof(ScanWyTile<40>)<=48*1024);
    const int h = static_cast<int>(blockIdx.x);
    const int hk = h & 15;
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const std::size_t state_head_off =
        static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
    load_state_tile(state_in, state_head_off, j0, v0, k0, gid, tig, s);

    __shared__ ScanWyTile<40> smem;

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);
    const int cp_r = tid >> 2;
    const int cp_c = (tid & 3) * 8;

    struct Entry {
        uint4 key[4],query[4],val;
        uint4 th,tl,ph,pl;
        float beta,cg,dec,ik,iq,st,sp,decay;
    };
    const auto read=[&](int c,Entry& a){
        const ChunkWy& wy=wy_buf[size_t(h)*num_chunks+c];
        const int i=c*32;
        if(tid<32){
            a.beta=wy.beta[tid];
            a.cg=wy.exp_cg[tid];
            a.dec=wy.exp_dec[tid];
            a.ik=wy.k_inv[tid];
            a.iq=wy.q_inv[tid];
        }
        if(!tid){a.st=wy.inv_st;a.sp=wy.inv_sp;a.decay=wy.chunk_decay;}
        a.val=*reinterpret_cast<const uint4*>(v+(i+cp_r)*size_t(v_stride)+128*h+j0+cp_c);
#pragma unroll
        for(int rep=0;rep<4;rep++){
            const auto row=size_t(i+hw+rep*8);
            const int off=hk*128+hl*8;
            a.key[rep]=*reinterpret_cast<const uint4*>(k+row*k_stride+off);
            a.query[rep]=*reinterpret_cast<const uint4*>(q+row*q_stride+off);
        }
        a.th=*reinterpret_cast<const uint4*>(&wy.t_hi[cp_r][cp_c]);
        a.tl=*reinterpret_cast<const uint4*>(&wy.t_lo[cp_r][cp_c]);
        a.ph=*reinterpret_cast<const uint4*>(&wy.p_hi[cp_r][cp_c]);
        a.pl=*reinterpret_cast<const uint4*>(&wy.p_lo[cp_r][cp_c]);
    };
    Entry a;
    read(0,a);
#pragma unroll 1
    for (int c=0;c<num_chunks;++c) {
        const int chunk_start=c*k_chunk;
        constexpr int valid=k_chunk;
        if (tid<32) {
            smem.beta[tid]=a.beta;
            smem.exp_cg[tid]=a.cg;
            smem.exp_dec[tid]=a.dec;
            smem.k_inv[tid]=a.ik;
            smem.q_inv[tid]=a.iq;
        }
        if(!tid){smem.inv_st=a.st;smem.inv_sp=a.sp;smem.chunk_decay=a.decay;}
        *reinterpret_cast<uint4*>(&smem.v[cp_r][cp_c])=a.val;
        __syncthreads();
#pragma unroll
        for(int rep=0;rep<4;rep++){
            const int r=hw+rep*8;
            split_store8(&smem.k_hi[r][hl*8],&smem.k_lo[r][hl*8],a.key[rep],smem.k_inv[r]);
            split_store8(&smem.u.q.hi[r][hl*8],&smem.u.q.lo[r][hl*8],a.query[rep],smem.q_inv[r]);
        }
        __syncthreads();

        uint4 th=a.th,tl=a.tl,ph=a.ph,pl=a.pl;
        if(c+1<num_chunks) read(c+1,a);
        float xt[4][4] = {};
        float qs[4][4] = {};
        mma_state_kq<true>(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, b_row_ld, b_col_ld,
                     xt, qs);
        __syncthreads();

        *reinterpret_cast<uint4*>(&smem.u.p2.t_hi[cp_r][cp_c])=th;
        *reinterpret_cast<uint4*>(&smem.u.p2.t_lo[cp_r][cp_c])=tl;
        *reinterpret_cast<uint4*>(&smem.u.p2.p_hi[cp_r][cp_c])=ph;
        *reinterpret_cast<uint4*>(&smem.u.p2.p_lo[cp_r][cp_c])=pl;
        if (w_k == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                smem.u.p2.x_red[v0 + gid][t0] = xt[nt][0];
                smem.u.p2.x_red[v0 + gid][t0 + 1] = xt[nt][1];
                smem.u.p2.x_red[v0 + gid + 8][t0] = xt[nt][2];
                smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
                smem.u.p2.qs_red[v0 + gid][t0] = qs[nt][0];
                smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
                smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2];
                smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
            }
        }
        __syncthreads();

        if (w_k == 0) {
            emit_chunk_outputs<true>(valid, chunk_start, h, v_heads, j0, v0, gid, tig, lane, xt, qs,
                               smem.u.p2.x_red, smem.u.p2.qs_red, smem.v, smem.beta, smem.exp_cg,
                               smem.exp_dec, smem.u.p2.t_hi, smem.u.p2.t_lo, smem.u.p2.p_hi,
                               smem.u.p2.p_lo, smem.inv_st, smem.inv_sp, out, smem.dd_hi,
                               smem.dd_lo, smem.inv_sdd[w_v]);
        }
        __syncthreads();

        update_state_tile(smem.dd_hi, smem.dd_lo, smem.k_hi, smem.k_lo, v0, k0, a_row_ld,
                          a_col_ld, smem.inv_sdd[w_v], smem.chunk_decay, s);

        if (c + 1 < num_chunks) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, gid, tig, s);
}

