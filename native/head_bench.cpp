// Isolate the two lossless Q8_0 layouts applicable to a Qwen4 output head.
// Dimensions match the installed GGUFs. No user weight data is needed.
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
int main(){
try{
    constexpr int N=248320,K=2048,M=8;
    constexpr auto fmt=weights::DenseFormat::q8_0;
    constexpr size_t blocks=size_t(N)*K/32;
    Buffer<unsigned char> raw(blocks*34), split(blocks*34), tiles(dense::s8tc_matrix_bytes(fmt,N,K));
    Buffer<__nv_bfloat16> x(M*K);
    Buffer<float> out(N*M);
    std::mt19937 rng(19151);
    std::vector<uint8_t> h(256*34*64);
    for(int i=0;i<h.size()/34;++i){
        __half s=__float2half((int(rng()%511)-255)/32768.f);std::memcpy(h.data()+i*34,&s,2);
        for(int j=0;j<32;++j)h[i*34+2+j]=uint8_t(rng());
    }
    for(size_t off=0;off<blocks*34;off+=h.size())
        check(cudaMemcpy(raw.data+off,h.data(),std::min(h.size(),blocks*34-off),cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> hx(M*K);
    for(auto& v:hx)v=__float2bfloat16_rn((int(rng()%511)-255)/256.f);
    check(cudaMemcpy(x.data,hx.data(),M*K*2,cudaMemcpyHostToDevice));
    dense::repack_to_s8tc(raw.data,fmt,N,K,tiles.data,nullptr);
    dense::split_q8_0(raw.data,blocks,split.data,split.data+blocks*32,nullptr);
    dense::q8_1_prewarm_scratch(nullptr);
    check(cudaDeviceSynchronize());
    weights::Dense a{split.data,split.data+blocks*32,nullptr,nullptr,N,K,32,fmt}, b=a;
    b.data=tiles.data;b.scales=nullptr;b.layout=weights::DenseLayout::s8tc_16x32;
    gpu::Facts f{}; cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
    f.cc_major=prop.major;f.cc_minor=prop.minor;f.sms=prop.multiProcessorCount;
    f.has_fp8=f.has_l2_evict_first=f.has_l2_hints_compiled=true;
    gpu::Paths p{};p.l2_hints=gpu::L2HintMode::evict_first;
    cudaEvent_t start,stop;check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
    auto measure=[&](const weights::Dense& w,int m){
        auto launch=[&]{dense::gemv(x.data,m,K,w,out.data,f,p,nullptr);};
        for(int j=0;j<8;++j)launch();
        check(cudaEventRecord(start));
        for(int j=0;j<64;++j)launch();
        check(cudaEventRecord(stop));check(cudaEventSynchronize(stop));float ms;
        check(cudaEventElapsedTime(&ms,start,stop));return ms/64;
    };
    for(int m:{8,6,4,2,1}){
        std::vector<float> v(N*m),u(N*m);
        double dif=0,err=0,peak=0;
        const float base=measure(a,m);
        check(cudaMemcpy(v.data(),out.data,v.size()*4,cudaMemcpyDeviceToHost));
        const float pack=measure(b,m);
        check(cudaMemcpy(u.data(),out.data,u.size()*4,cudaMemcpyDeviceToHost));
        for(int j=0;j<v.size();++j){
            if(!std::isfinite(v[j])||!std::isfinite(u[j]))throw std::runtime_error("invalid score");
            dif+=std::abs(u[j]-v[j]);err+=std::abs(v[j]);peak=std::max(peak,double(std::abs(u[j]-v[j])));
        }
        std::printf("m=%d split %.4f ms (%.1f GB/s), tiled %.4f ms (%.1f GB/s), score delta max=%g relative L1=%g\n",
            m,base,blocks*34/(base*1.e6),pack,blocks*34/(pack*1.e6),peak,dif/err);
    }
    cudaEventDestroy(stop);cudaEventDestroy(start);
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
