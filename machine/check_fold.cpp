#include "models/qwen4/kernels.h"
#include "kernels/dense/dense.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace seppia;
namespace dense = seppia::kernels::dense;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Buffer{
    T* data=nullptr;
    Buffer(size_t n){check(cudaMalloc(&data,n*sizeof(T)));}
    ~Buffer(){if(data)cudaFree(data);}
    Buffer(const Buffer&)=delete;
};


#include "native89.hpp"
using bf=__nv_bfloat16;
namespace q4=seppia::models::qwen4::kernels_q4;
int main(int argc,char**){
try{
    constexpr int N=8192,D=2048,U=4*D;
    Buffer<bf> x(N*U),y(N*U),copy(N*U),out(N*D+32),ref(N*D+32);
    Buffer<uint16_t> tap(N*D*3+32),alt(N*D*3+32);
    Buffer<float> rs(N),cs(U);
    auto skip=[&](int n,int slot,const void* p,void* dst){
        if(ada89::fold(p,y.data,rs.data,cs.data,out.data,dst,n,3,slot,nullptr))
            throw std::runtime_error("invalid path accepted");
    };
    ada89::select("off");
    skip(N,-1,x.data,nullptr);
    ada89::select("auto");
    if(!ada89::ready())throw std::runtime_error("SM89 required");
    skip(127,-1,x.data,nullptr); skip(128,-1,x.data,tap.data);
    skip(128,3,x.data,tap.data); skip(N,2,x.data+1,tap.data);
    std::mt19937 rng(811);
    std::vector<bf> v(N*U);
    for(auto& h:v)h=__float2bfloat16_rn((int(rng()%511)-255)/256.f);
    check(cudaMemcpy(x.data,v.data(),v.size()*2,cudaMemcpyHostToDevice));
    for(auto& h:v)h=__float2bfloat16_rn((int(rng()%65535)-32767)/512.f);
    check(cudaMemcpy(y.data,v.data(),v.size()*2,cudaMemcpyHostToDevice));
    std::vector<float> r(N),c(U);
    std::vector<uint16_t> a(N*D*3+32),b(a.size());
    size_t comparisons=0;
    cudaStream_t s{};check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto same=[&](const void* ref,const void* got,size_t n,int mode){
        check(cudaMemcpy(a.data(),ref,n*2,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(),got,n*2,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<n;i++)if(a[i]!=b[i]){
            std::printf("v=%d differing element %zu %04x %04x\n",mode,i,a[i],b[i]);
            throw std::runtime_error("different output");
        }
        comparisons+=n;
    };
    auto launch=[&](int mode,int n,int slot){
        if(mode==0){
            dense::scale_bf16_rows_cols(copy.data,U,rs.data,cs.data,n,U,s);
            q4::hc_pre_mix(x.data,copy.data,ref.data,n,D,4,s,slot<0?nullptr:alt.data,3,slot);
        }else if(!ada89::fold(x.data,y.data,rs.data,cs.data,out.data,slot<0?nullptr:tap.data,n,3,slot,s))
            throw std::runtime_error("missing HC fold");
    };
    auto measure=[&](int v,int n){
        cudaEvent_t start,stop;check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
        for(int j=0;j<10;j++)launch(v,n,-1);
        check(cudaEventRecord(start,s));
        for(int j=0;j<96;j++)launch(v,n,-1);
        check(cudaEventRecord(stop,s));check(cudaEventSynchronize(stop));float ms;
        check(cudaEventElapsedTime(&ms,start,stop));cudaEventDestroy(stop);cudaEventDestroy(start);
        return ms*1000/96;
    };
    int cases=0;
    for(int scale=0;scale<4;scale++){
        auto val=[&](){
            return scale==3?1.f:scale==2?(rng()%2?0.f:1.f):scale==1?
                   std::ldexp(1.f,int(rng()%85)-42):(int(rng()%511)-255)/192.f;
        };
        for(auto& h:r)h=val();
        for(auto& h:c)h=val();
        check(cudaMemcpy(rs.data,r.data(),r.size()*4,cudaMemcpyHostToDevice));
        check(cudaMemcpy(cs.data,c.data(),c.size()*4,cudaMemcpyHostToDevice));
        for(int n:{128,253,512,1025,N}){
            for(int slot:{-1,0,2}){
                const size_t total=size_t(n)*D+32,end=slot>=0?size_t(n)*D*3+32:32;
                check(cudaMemcpyAsync(copy.data,y.data,n*U*2,cudaMemcpyDeviceToDevice,s));
                check(cudaMemsetAsync(ref.data,0xe7,total*2,s));
                check(cudaMemsetAsync(alt.data,0x96,end*2,s));
                launch(0,n,slot);check(cudaStreamSynchronize(s));
                {
                    constexpr int mode=1;
                    check(cudaMemsetAsync(out.data,0xe7,total*2,s));
                    check(cudaMemsetAsync(tap.data,0x96,end*2,s));
                    launch(mode,n,slot);check(cudaStreamSynchronize(s));
                    same(ref.data,out.data,total,mode);
                    same(alt.data,tap.data,end,mode);
                    ++cases;
                }
            }
            if(argc>1 && n>=512 && scale==3){
                for(int round=0;round<3;round++){
                    float base=measure(0,n);
                    std::printf("n=%d ref=%6.1f ",n,base);
                    std::printf(" fold=%.1f",measure(1,n));
                    std::printf(" ref=%.1f\n",measure(0,n));
                }
            }
        }
    }
    cudaStreamDestroy(s);
    if(ada89::stats().fold_executions<unsigned(cases))throw std::runtime_error("missing counter");
    ada89::close();
    std::printf("Passed %d pre-mix cases, %zu BF16 outputs including taps and padding match bitwise\n",cases,comparisons);
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
