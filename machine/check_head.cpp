// Bitwise and adversarial tests for the bounded greedy head. No model
// weights or user activations are needed. Also verify CUDA graph replays.
#include "native89.hpp"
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


#include <string>
#include <bit>
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
uint32_t seed=0xa1d4df60u;
uint32_t rnd(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
int main(int argc,char**){
try{
    constexpr int V=248320,K=2048,M=8,margin=64;
    constexpr auto fmt=weights::DenseFormat::q8_0;
    constexpr size_t blocks=size_t(V)*K/32;
    Buffer<uint8_t> split(blocks*34);
    Buffer<__nv_bfloat16> x(M*K);
    Buffer<float> scores(V*M+margin),screen(V*M+margin);
    std::vector<uint8_t> qs(blocks*32);
    std::vector<__half> scales(blocks);
    std::vector<__nv_bfloat16> hx(M*K);
    std::vector<float> full(V*M+margin),upper(full.size()),got(full.size());
    weights::Dense w{split.data,split.data+blocks*32,nullptr,nullptr,V,K,32,fmt};
    gpu::Facts f{}; cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
    f.cc_major=prop.major;f.cc_minor=prop.minor;f.sms=prop.multiProcessorCount;
    f.has_fp8=f.has_l2_evict_first=f.has_l2_hints_compiled=true;
    gpu::Paths paths{};paths.l2_hints=gpu::L2HintMode::evict_first;
    dense::q8_1_prewarm_scratch(nullptr);check(cudaDeviceSynchronize());
    auto scratch=dense::q8_1_scratch();
    cudaStream_t s;check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    size_t cases=0,all_checks=0,highest=0,exact=0;
    ada89::select("off");
    ada89::allow_head(w.data,w.scales);
    require(!ada89::cache_head(w.data,w.scales,s),"disabled mode");
    for(int type=0;type<4;type++){
        if(type<2){
            // Uniform codes including -128, both scale signs, zeros and
            // FP16 subnormals, plus a few strongly correlated vocabulary rows.
            for(int r=0;r<V;r++){
                int target=(r*1393+31)%V;
                for(int b=0;b<64;b++){
                    int j=r*64+b;
                    int scale=int(rnd()%511)-255;
                    scales[j]=__float2half(scale/32768.f);
                    if(type==1){
                        unsigned short bits=(j%2?0x8000:0)|(rnd()%0x7c00u);
                        std::memcpy(&scales[j],&bits,2);
                    }
                    for(int t=0;t<32;t++){
                        int col=b*32+t;
                        uint8_t code=uint8_t(rnd());
                        if(type==0 && target<8 && col<402)
                            code=uint8_t((((target+col)&1)==0)==(scale<0)?-95:95);
                        qs[j*32+t]=code;
                    }
                }
            }
            // Two exact duplicates on different tiles plus one near duplicate.
            for(int r:{1,static_cast<int>(V-17),int(V-1)}){
                std::memcpy(qs.data()+r*K,qs.data(),K);
                std::memcpy(scales.data()+r*64,scales.data(),128);
            }
            qs.back()^=1;
        }else if(type==2){
            // Extreme low nibbles in matching or opposite directions.
            for(size_t i=0;i<qs.size();i++)qs[i]=uint8_t(((i*33+(i>>11))&0xf0)|((i&1)?15:0));
            for(size_t j=0;j<scales.size();j++)scales[j]=__float2half((j&32)?0.03125f:-0.0625f);
        }else{
            const unsigned short sNaN=0x7e00;
            std::memcpy(scales.data(),&sNaN,2);
        }
        check(cudaMemcpy(split.data,qs.data(),qs.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpy(split.data+blocks*32,scales.data(),blocks*2,cudaMemcpyHostToDevice));
        ada89::select("auto");
        require(ada89::ready(),"missing native image");
        require(!ada89::cache_head(w.data,w.scales,s),"unregistered buffer");
        ada89::allow_head(w.data,w.scales);
        require(!ada89::cache_head(w.scales,w.data,s),"different matrix");
        require(ada89::cache_head(w.data,w.scales,s),"could not prepare sketch");
        require(ada89::cache_head(w.data,w.scales,s),"repeat preparation");
        check(cudaStreamSynchronize(s));
        for(int m:{8,4,6}){
            auto ref=[&]{dense::gemv(x.data,m,K,w,scores.data,f,paths,s);};
            auto run=[&](bool bounds_only){
                dense::prepare_q8_1(x.data,m,K,false,s);
                ada89::head(scratch.qs,reinterpret_cast<const float2*>(scratch.ds),
                            screen.data,m,s,bounds_only);
            };
            cudaGraph_t g;cudaGraphExec_t e;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            run(false);check(cudaStreamEndCapture(s,&g));check(cudaGraphInstantiate(&e,g,0));
            for(int pat=0;pat<(type==3?1:9);pat++){
                for(int j=0;j<M*K;j++){
                    float a=(int(rnd()%511)-255)/256.f;
                    if(pat==0)a=((j+(j/K))&1)?-1.f:1.f;
                    if(pat==1)a=0.f;
                    if(pat==2)a=(j%K==31)?1.f:0.f;
                    if(pat==3)a=1.f;
                    if(pat==4)a=-1.f;
                    if(pat==5)a*=1.e-26f;
                    if(pat==6)a*=1.e21f;
                    if(pat==7)a*=1.e25f;
                    hx[j]=__float2bfloat16_rn(a);
                }
                check(cudaMemcpyAsync(x.data,hx.data(),M*K*2,cudaMemcpyHostToDevice,s));
                size_t n=V*m+margin;
                check(cudaMemsetAsync(scores.data,0x25,n*4,s));check(cudaMemsetAsync(screen.data,0x25,n*4,s));
                ref();run(true);check(cudaStreamSynchronize(s));
                check(cudaMemcpy(full.data(),scores.data,n*4,cudaMemcpyDeviceToHost));
                check(cudaMemcpy(upper.data(),screen.data,n*4,cudaMemcpyDeviceToHost));
                auto before=ada89::stats();
                check(cudaGraphLaunch(e,s));check(cudaStreamSynchronize(s));
                auto after=ada89::stats();
                require(after.head_executions==before.head_executions+1,"graph replay counter");
                check(cudaMemcpy(got.data(),screen.data,n*4,cudaMemcpyDeviceToHost));
                size_t kept=0;
                for(int a=0;a<m;a++){
                    float best=-INFINITY;
                    for(int i=V*a;i<V*(a+1);i++)best=std::fmax(best,full[i]);
                    for(int i=V*a;i<V*(a+1);i++){
                        if(type<3 && !(upper[i]>=full[i]))throw std::runtime_error("unsafe upper bound");
                        bool same=std::bit_cast<unsigned>(got[i])==std::bit_cast<unsigned>(full[i]) ||
                                  (std::isnan(got[i]) && std::isnan(full[i]));
                        if(same) {++kept;++exact;}
                        else require(got[i]==-INFINITY && full[i]<best,"lost maximum or changed survivor");
                        if(full[i]==best)++highest;
                    }
                }
                all_checks+=size_t(m)*V;
                require(kept==m*(after.head_candidates-before.head_candidates),"survivor count");
                if(pat==1 || pat==7 || type==3)require(kept==m*V,"expected all rows");
                require(!std::memcmp(full.data()+V*m,got.data()+V*m,margin*4) &&
                        !std::memcmp(full.data()+V*m,upper.data()+V*m,margin*4),"guard changed");
                if(argc>1 && !type && !pat){
                    auto measure=[&](bool opt){
                        cudaEvent_t begin,end;check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
                        auto launch=[&]{if(opt)check(cudaGraphLaunch(e,s));else ref();};
                        for(int j=0;j<12;++j)launch();
                        check(cudaEventRecord(begin,s));
                        for(int j=0;j<192;++j)launch();
                        check(cudaEventRecord(end,s));check(cudaEventSynchronize(end));float ms;
                        check(cudaEventElapsedTime(&ms,begin,end));cudaEventDestroy(end);cudaEventDestroy(begin);
                        return ms*1000/192;
                    };
                    float a=measure(false),b=measure(true),c=measure(false);
                    std::printf("m=%d remaining=%zu full %.2f guarded %.2f full %.2f us\n",m,kept/m,a,b,c);
                }
                cases++;
            }
            check(cudaGraphExecDestroy(e));check(cudaGraphDestroy(g));
        }
        ada89::close();
    }
    cudaStreamDestroy(s);
    std::printf("Passed %zu argmax tests, %zu logits, %zu retained, %zu maxima incl. ties, no lost winner\n",
        cases,all_checks,exact,highest);
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}

