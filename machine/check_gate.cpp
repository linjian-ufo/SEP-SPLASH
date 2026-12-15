// Compare 4090 D shared-expert SwiGLU with the original CUDA S8TC path
// on identical data, including partial batches. Time rotating real-sized
// matrices to avoid reporting a cache-only result.
#include "native89.hpp"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>
namespace seppia::kernels::dense::detail {
void s8tc_swiglu_q8(const weights::Dense&,const weights::Dense&,int,const int32_t*,const float2*,float*,uint32_t*,
                    uint16_t*,int32_t*,float2*,bool,int,bool,bool,Stream);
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
    Buf<uint16_t> out{8*512};
    Buf<int32_t> q{8*512/4};
    Buf<float2> d{8*512/32};
    void reset(){init(out);init(q);init(d);}
};
struct Fixture {
    const int rows,cols;
    const size_t stride=kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q8_0,rows,cols);
    Buf<unsigned char> tile{stride*128};
    Buf<int32_t> q{size_t(2*cols)};
    Buf<float2> ds{size_t(cols/4)};
    Buf<float> part{16*7*2*8*32};
    Buf<unsigned> sync{16};
    Outputs a,b;
    weights::Dense w{};
    int mask=3;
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
        for(size_t i=0;i<stride;i+=544)for(int j=0;j<512;j+=4){
            unsigned z=rnd();std::memcpy(base.data()+i+j,&z,4);
        }
        for(int i=64;i<128;i++)std::copy(base.begin(),base.end(),tile.h.begin()+stride*i);
        for(auto& v:q.h)v=int(rnd());
        for(auto& v:ds.h)v={float(int(rnd()%10000)-5000)*1.e-6f,0.f};
        tile.put();q.put();ds.put();
        ok(cudaMemset(sync.d,0,16*sizeof(unsigned)));
    }
    void run(bool hw,int m,int it){
        w.data=tile.d+(it%64)*stride;
        auto& o=hw?b:a;
        auto u=w;u.data=tile.d+(it%64+64)*stride;
        auto* out=(mask&1)?o.out.d:nullptr;
        auto* qo=(mask&2)?o.q.d:nullptr;
        auto* dso=(mask&2)?o.d.d:nullptr;
        if(hw)require(ada89::gate(w.data,u.data,q.d,ds.d,part.d,sync.d,out,qo,dso,m,measure,true),"SwiGLU skipped");
        else kernels::dense::detail::s8tc_swiglu_q8(w,u,m,q.d,ds.d,part.d,sync.d,out,o.q.d,o.d.d,
                                                        !!(mask&2),114,false,true,measure);
    }
    void test(int m){
        for(mask=0;mask<4;mask++){
            a.reset();b.reset();
            run(false,m,0);
            ok(cudaMemset(part.d,0xff,part.h.size()*sizeof(float)));
            run(true,m,0);
            same(a.out,b.out,"BF16");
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
    ada89::select("packed");
    require(ada89::ready(),"SM89 device required");
    std::printf("SM89 SHA %s\n",ada89::stats().sha);
    Fixture f(512,2048);
    for(int trial=0;trial<4;trial++){
        for(auto& v:f.q.h)v=int(rnd());
        for(auto& v:f.ds.h)v={float(int(rnd()%10000)-5000)*1.e-6f,0.f};
        if(trial==3)for(auto& s:f.ds.h)s={0.f,0.f};
        f.q.put();f.ds.put();
        for(int m=2;m<=8;m++) {
            const auto old=ada89::stats().gate_executions;
            f.test(m);
            require(ada89::stats().gate_executions==old+4,"unexpected gate dispatch");
        }
    }
    printf("112 SwiGLU checks, %zu values agree\n",checked);
    if(argc>1 && std::string(argv[1])=="bench"){
        for(auto& v:f.ds.h)v={float(int(rnd()%10000)-5000)*1.e-6f,0.f};
        f.ds.put();
        f.mask=2;
        for(int trial=0;trial<4;trial++)for(int m:{8,6,4}){
            const float ref=f.median(false,m);
            const float value=f.median(true,m);
            printf("m%d ref %.3f gate %.3f ref %.3f\n",m,ref,value,f.median(false,m));fflush(stdout);
        }
    }
    ada89::close();
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
