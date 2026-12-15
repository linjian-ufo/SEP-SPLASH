// Compare the 4090 D HC reduction with the original CUDA S8TC path
// on identical data, including partial batches. Time rotating real-sized
// matrices to avoid reporting a cache-only result.
#include "native89.hpp"
#include "hc.hpp"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>
namespace seppia::kernels::dense::detail {
void s8tc_silu_q8_fused(const weights::Dense&,int,const int32_t*,const float2*,float*,uint32_t*,
                        uint16_t*,float*,int32_t*,float2*,const SiluQ8Spec&,int,bool,bool,Stream);
}
using namespace seppia;
namespace {
void ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
unsigned seed=0x896401u;
unsigned rnd(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
template<typename A>struct Buf{
    A* d{};std::vector<A> h;
    explicit Buf(size_t n):h(n){ok(cudaMalloc(&d,n*sizeof(A)));}
    ~Buf(){cudaFree(d);}
    Buf(const Buf&)=delete;
    Buf& operator=(const Buf&)=delete;
    void put(){ok(cudaMemcpy(d,h.data(),h.size()*sizeof(A),cudaMemcpyHostToDevice));}
    void read(){ok(cudaMemcpy(h.data(),d,h.size()*sizeof(A),cudaMemcpyDeviceToHost));}
};
cudaStream_t measure{};
size_t checked=0;
template<class S>void same(Buf<S>& x,Buf<S>& y,const char* name){
    x.read();y.read();
    checked+=x.h.size();
    int errors=0;
    for(size_t i=0;i<x.h.size();i++){
        if(!std::memcmp(&x.h[i],&y.h[i],sizeof(S)))continue;
        if(errors++<3){
            unsigned long long a=0,b=0;
            std::memcpy(&a,&x.h[i],sizeof(S));std::memcpy(&b,&y.h[i],sizeof(S));
            std::fprintf(stderr,"%s [%zu]: ref=0x%llx sm89=0x%llx\n",name,i,a,b);
        }
    }
    require(!errors,"mismatch");
}
template<typename S>void init(Buf<S>& v){ok(cudaMemset(v.d,0xcc,v.h.size()*sizeof(S)));}
struct Outputs {
    Buf<uint16_t> out{8*256};
    Buf<float> tail{8*4};
    Buf<int32_t> q{8*256/4};
    Buf<float2> d{8*256/32};
    void reset(){init(out);init(tail);init(q);init(d);}
};
struct Fixture {
    const int rows,cols;
    const size_t stride=kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q8_0,rows,cols);
    Buf<unsigned char> tile{stride*64};
    Buf<int32_t> q{size_t(2*cols)};
    Buf<float2> ds{size_t(cols/4)};
    Buf<float> part{8*9*8*32};
    Buf<unsigned> sync{9};
    Outputs a,b;
    weights::Dense w{};
    int mask=7;
    Fixture(int r,int k):rows(r),cols(k){
        require(stride==size_t((rows+15)/16*16)*cols*34/32,"unexpected layout");
        w.rows=r;w.cols=k;w.format=weights::DenseFormat::q8_0;w.layout=weights::DenseLayout::s8tc_16x32;
        std::vector<unsigned char> base(stride);
        for(size_t i=0;i<stride;i+=544){
            for(int j=0;j<512;j+=4){unsigned z=rnd();std::memcpy(base.data()+i+j,&z,4);}
            for(int j=0;j<16;j++){
                uint16_t scale=uint16_t((rnd()&0x8000)|((rnd()%8192)+4096));
                std::memcpy(base.data()+i+512+2*j,&scale,2);
            }
        }
        for(int i=0;i<64;i++)std::copy(base.begin(),base.end(),tile.h.begin()+stride*i);
        for(auto& v:q.h)v=int(rnd());
        for(auto& v:ds.h)v={float(int(rnd()%10000)-5000)*1.e-6f,0.f};
        tile.put();q.put();ds.put();
        ok(cudaMemset(sync.d,0,9*sizeof(unsigned)));
    }
    void run(bool hw,int m,int it){
        w.data=tile.d+(it%64)*stride;
        auto& o=hw?b:a;
        kernels::dense::SiluQ8Spec spec{};
        spec.silu_rows=256;spec.tail_rows=(mask&2)?4:0;spec.pre_scale=.25f;spec.tail_scale=2.f;
        auto* out=(mask&1)?o.out.d:nullptr;
        auto* tail=(mask&2)?o.tail.d:nullptr;
        if(hw)require(ada89::hc_reduce(w.data,q.d,ds.d,part.d,sync.d,out,tail,o.q.d,o.d.d,rows,m,
                                        measure,true),"missing native reduce");
        else kernels::dense::detail::s8tc_silu_q8_fused(w,m,q.d,ds.d,part.d,sync.d,out,tail,o.q.d,o.d.d,
                                                        spec,114,false,true,measure);
    }
    void test(int m){
        for(mask=0;mask<4;mask++){
            a.reset();b.reset();
            run(false,m,0);
            ok(cudaMemset(part.d,0xff,part.h.size()*sizeof(float)));
            run(true,m,0);
            same(a.out,b.out,"BF16");same(a.tail,b.tail,"injection");
            same(a.q,b.q,"Q8 codes");same(a.d,b.d,"Q8 scales");
            sync.read();for(auto v:sync.h)require(v==0,"reduction state not reset");
        }
        mask=3;
    }
    float median(bool hw,int m){
        cudaEvent_t start{},end{};
        ok(cudaEventCreate(&start));ok(cudaEventCreate(&end));
        std::vector<float> us;
        ok(cudaStreamCreateWithFlags(&measure,cudaStreamNonBlocking));
        cudaGraph_t graph{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(measure,cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<64;j++)run(hw,m,j);
        ok(cudaStreamEndCapture(measure,&graph));
        ok(cudaGraphInstantiate(&exec,graph,0));
        ok(cudaGraphLaunch(exec,measure));
        ok(cudaStreamSynchronize(measure));
        constexpr int reps=5;
        for(int s=0;s<5;s++){
            ok(cudaEventRecord(start,measure));
            for(int j=0;j<reps;j++)ok(cudaGraphLaunch(exec,measure));
            ok(cudaEventRecord(end,measure));ok(cudaEventSynchronize(end));float ms;
            ok(cudaEventElapsedTime(&ms,start,end));us.push_back(ms*1000/(reps*64));
        }
        ok(cudaGraphExecDestroy(exec));ok(cudaGraphDestroy(graph));ok(cudaStreamDestroy(measure));
        measure=nullptr;
        ok(cudaEventDestroy(start));ok(cudaEventDestroy(end));
        std::sort(us.begin(),us.end());return us[2];
    }
};
}
int main(int argc,char** argv)try {
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    ada89::select("packed"); // block automatic dispatch for the reference
    require(ada89::ready(),"SM89 required");
    const bool bench=argc>1 && std::string(argv[1])=="bench";
    std::printf("SM89 SHA %s\n",ada89::stats().sha);
    std::puts("rows,cols,m,reference_us,native_us,ratio");
    int cases=0;
    for(auto [r,k]:std::vector<std::pair<int,int>>{{260,8192},{272,8192}}){
        Fixture f(r,k);
        for(int m=2;m<=8;m++){
            const auto old=ada89::stats().hc_executions;
            f.test(m);cases+=4;
            require(ada89::stats().hc_executions==old+4,"invalid dispatch");
        }
        if(bench)for(int m:{8,6,4}){
            float a=f.median(false,m),b=f.median(true,m);
            std::printf("%d,%d,%d,%.3f,%.3f,%.4f\n",r,k,m,a,b,a/b);
        }
        std::fflush(stdout);
    }
    std::printf("Passed %d HC cases. %zu values including padding and disabled outputs match bitwise\n",cases,checked);
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
