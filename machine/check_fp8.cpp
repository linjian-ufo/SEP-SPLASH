// Bitwise checks for the FP8 gate, output projection and byte expansion.
#include "e4m3.hpp"
#include <bit>
#include <cmath>
#include "native89.hpp"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>
#include <cuda_bf16.h>
#include "kernels/norm/norm.h"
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


// Reference the finite FP8 values used by quantized dense weights. The
// two reserved bit patterns also exercise the upstream bit-layout
// conversion, which treats their fields as an extended finite exponent.
uint16_t reference(unsigned c){
    int e=(c>>3)&15,frac=c&7;
    float x=std::ldexp(float(e?frac+8:frac),e?e-10:-9);
    if(c&128)x=-x;
    return uint16_t(std::bit_cast<uint32_t>(x)>>16);
}
void validate_pairs() {
    Buf<uint32_t> t(65536*2);
    ada89::fp8_test(t.d,nullptr);
    t.read();
    for(unsigned j=0;j<65536;j++) {
        for(unsigned half=0;half<2;half++){
            unsigned c=half?65535u-j:j;
            auto expected=uint32_t(reference(c&255))|(uint32_t(reference(c>>8))<<16);
            require(t.h[j*2+half]==expected,"E4M3 conversion");
        }
    }
}
struct Fixture {
    const int rows,cols,count;
    const size_t stride,blocks;
    Buf<uint8_t> storage;
    Buf<float> scales;
    Buf<uint16_t> x,tmp{8*512},a,b;
    weights::Dense w{};
    gpu::Facts facts;
    gpu::Paths paths;
    Fixture(int r,int k):rows(r),cols(k),count(r==512?96:24),stride(size_t(r)*k),
        blocks((r==512?2:1)*count),storage(stride*blocks),scales(r*blocks),x(8*k*count),a(r*8),b(r*8) {
        facts.cc_major=8;facts.cc_minor=9;facts.sms=114;facts.l2_bytes=72u<<20;facts.has_fp8=true;
        facts.has_l2_evict_first=true;facts.has_l2_hints_compiled=true;
        paths.l2_hints=gpu::L2HintMode::evict_first;
        w.rows=r;w.cols=k;w.format=weights::DenseFormat::fp8;
        for(auto& q:storage.h){
            const uint8_t val=rnd();
            q=(val&127)==127?0:val;
        }
        for(auto& v:scales.h)v=float(int(rnd()%1553)-776)*.000003f;
        for(auto& v:x.h)v=uint16_t((rnd()&0x8000u)|(rnd()%2048+14592));
        std::fill_n(x.h.begin(),k,0);
        storage.put();scales.put();x.put();
    }
    void run(bool hw,int m,int it) {
        w.data=storage.d+stride*it;w.scales=scales.d+it*rows;
        auto* xb=x.d+it*8*cols;auto* bf=(hw?b:a).d;
        if(rows==512){
            auto y=w;y.data=storage.d+stride*(count+it);y.scales=scales.d+(count+it)*rows;
            if(hw)require(ada89::fp8_gate(w,y,xb,bf,m,measure,true),"gate skipped");
            else {
                kernels::dense::gemv_bf16(xb,m,cols,w,bf,facts,paths,measure);
                kernels::dense::gemv_bf16(xb,m,cols,y,tmp.d,facts,paths,measure);
                auto* g=reinterpret_cast<__nv_bfloat16*>(bf);
                kernels::norm::swiglu_split(g,reinterpret_cast<__nv_bfloat16*>(tmp.d),g,m*512,measure);
            }
        }else if(hw)require(ada89::fp8_output(w,xb,bf,m,measure,true),"output skipped");
        else kernels::dense::gemv_bf16(xb,m,cols,w,bf,facts,paths,measure);
    }
    void check() {
        for(int it=0;it<16;it++)for(int m=2;m<=8;m++){
            init(a);init(b);run(false,m,it);run(true,m,it);
            same(a,b,rows==512?"paired SwiGLU":"output");
        }
        // Unsupported descriptors must stay on the ordinary dispatch.
        require(!ada89::fp8_output(w,x.d,b.d,1,measure,true),"M=1 dispatch");
        require(!ada89::fp8_gate(w,w,x.d,b.d,9,measure,true),"M=9 dispatch");
        auto other=w;other.format=weights::DenseFormat::q8_0;
        require(!ada89::fp8_gate(w,other,x.d,b.d,8,measure,true),"mixed input");
        require(!ada89::fp8_output(other,x.d,b.d,8,measure,true),"other format");
        other=w;other.row_map=reinterpret_cast<int*>(b.d);
        require(!ada89::fp8_gate(w,other,x.d,b.d,8,measure,true),"gathered gate");
        require(!ada89::fp8_output(other,x.d,b.d,8,measure,true),"gathered projection");
    }
    float median(bool hw,int m){
        cudaEvent_t start{},end{};
        ok(cudaEventCreate(&start));ok(cudaEventCreate(&end));
        std::vector<float> us;
        ok(cudaStreamCreateWithFlags(&measure,cudaStreamNonBlocking));
        cudaGraph_t graph{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(measure,cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<count;j++)run(hw,m,j);
        ok(cudaStreamEndCapture(measure,&graph));
        ok(cudaGraphInstantiate(&exec,graph,0));
        ok(cudaGraphLaunch(exec,measure));
        ok(cudaStreamSynchronize(measure));
        constexpr int reps=5;
        for(int s=0;s<5;s++){
            ok(cudaEventRecord(start,measure));
            for(int j=0;j<reps;j++)ok(cudaGraphLaunch(exec,measure));
            ok(cudaEventRecord(end,measure));ok(cudaEventSynchronize(end));float ms;
            ok(cudaEventElapsedTime(&ms,start,end));us.push_back(ms*1000/(reps*count));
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
    require(ada89::ready(),"SM89 required");
    std::printf("SM89 SHA %s\n",ada89::stats().sha);
    validate_pairs();
    for(int rows:{512,2048}) {
        Fixture f(rows,rows==512?2048:4096);
        const auto before=ada89::stats();
        f.check();
        const auto after=ada89::stats();
        require(after.paired_executions-before.paired_executions==(rows==512?112u:0u),"gate dispatch count");
        require(after.output_executions-before.output_executions==(rows==512?0u:112u),"output dispatch count");
        if(argc>1 && std::string(argv[1])=="bench"){
            for(int trial=0;trial<4;trial++)for(int m:{8,6,4}){
                const float a=f.median(false,m);
                const float b=f.median(true,m);
                std::printf("rows=%d m=%d ref=%.4f new=%.4f ref=%.4f\n",rows,m,a,b,f.median(false,m));
            }
        }
    }
    std::printf("65,536 E4M3 pairs, 224 tensor cases, %zu values incl. padding agree\n",checked);
    ada89::close();
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
