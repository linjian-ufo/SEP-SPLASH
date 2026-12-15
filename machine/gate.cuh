// 512 x 2048 shared SwiGLU, Q8_0 weights and grouped Q8 activations.
// Keep the split boundaries and the order of rounded additions unchanged.
#pragma once
namespace ada89 {
__device__ __forceinline__ void gate_dot(const Tile& tile,u32 q0,u32 q1,float dx,float dy,
                                        int lane,float4& a){
    const auto policy=l2::policy<l2::Evict::first>();
    const uint4 wt=l2::ld_stream<l2::Evict::first>(tile.q+lane,policy);
    const float lo=__half2float(__ldg(tile.d+lane/4));
    const float hi=__half2float(__ldg(tile.d+lane/4+8));
    const int4 c=tile_dot(wt,q0,q1);
    a.x=__fmaf_rn(lo*dx,float(c.x),a.x);
    a.y=__fmaf_rn(lo*dy,float(c.y),a.y);
    a.z=__fmaf_rn(hi*dx,float(c.z),a.z);
    a.w=__fmaf_rn(hi*dy,float(c.w),a.w);
}
extern "C" __global__ void __launch_bounds__(256)
ada89_shared_gate(const Tile* __restrict__ wg,const Tile* __restrict__ wu,
        const int* __restrict__ q,const float2* __restrict__ ds,float* __restrict__ scratch,
        u32* __restrict__ sync,u16* __restrict__ out,int* __restrict__ qo,float2* __restrict__ dso,int m){
    count_call<7>();
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
    const int row=blockIdx.x,k=blockIdx.y,sub=warp%4;
    const int wBase=(2*row+warp/4)*64;
    const int v=(g<m?g:0)*512+t,x=(2*t<m?2*t:0)*64,y=(2*t+1<m?2*t+1:0)*64;
    float4 a{},b{};
#pragma unroll
    for(int i=0;i<3;i++){
        const int j=9*k+sub+i*4;
        bool valid=i<2||sub==0||(sub==1&&k==6);
        if(valid){
            const int c=j;
            const u32 q0=__ldg(q+8*c+v),q1=__ldg(q+8*c+v+4);
            const float dx=__ldg(&ds[c+x].x),dy=__ldg(&ds[c+y].x);
            gate_dot(wg[wBase+c],q0,q1,dx,dy,lane,a);
            gate_dot(wu[wBase+c],q0,q1,dx,dy,lane,b);
        }
    }
    __shared__ float2 tmp[8][128];
    __shared__ int ready;
    auto slot=[](int offset){return offset^((offset>>4)&7);};
    tmp[warp][slot(lane*2)]=make_float2(a.x,b.x);
    tmp[warp][slot(lane*2+1)]=make_float2(a.y,b.y);
    tmp[warp][slot(lane*2+64)]=make_float2(a.z,b.z);
    tmp[warp][slot(lane*2+65)]=make_float2(a.w,b.w);
    __syncthreads();
    const int base=row*7*32*m+tid;
    auto* partial=reinterpret_cast<float2*>(scratch);
    if(warp<m){
        const int z=slot((lane&15)*8+warp),h=(lane>>4)*4;
        const float2 x0=tmp[h][z],x1=tmp[h+1][z],x2=tmp[h+2][z],x3=tmp[h+3][z];
        const float2 val=make_float2((x0.x+x1.x)+(x2.x+x3.x),(x0.y+x1.y)+(x2.y+x3.y));
        __stcg(partial+base+k*32*m,val);
    }
    __syncthreads();
    if(!tid){
        u32 ticket;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;":"=r"(ticket):"l"(sync+row):"memory");
        ready=ticket==6;
        if(ticket==6)sync[row]=0;
    }
    __syncthreads();
    if(!ready||warp>=m)return;
    float gate=0,up=0;
#pragma unroll
    for(int i=0;i<7;i++){
        const float2 f=__ldcg(partial+base+i*32*m);
        gate+=f.x;up+=f.y;
    }
    const float gf=round_bf16(gate),uf=round_bf16(up);
    const u16 bits=f32_to_bf16_bits((gf/(1.f+expf(-gf)))*uf);
    if(out)out[warp*512+row*32+lane]=bits;
    if(qo&&dso)emit_quant(bits,qo,dso,warp*16+row,lane);
}
}

