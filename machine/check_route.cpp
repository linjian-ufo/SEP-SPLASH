// Verify the native SM89 router against the original Seppia top-8 path.
#include "native89.hpp"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>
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

struct Snapshot{
    std::vector<float> score,weight;
    std::vector<int> index;
    std::vector<uint16_t> extra;
};
struct Fixture{
    static constexpr int copies=144,stride=257*2048;
    Buf<uint16_t> input{8*2048},w{copies*stride},extra{16};
    Buf<int> ix{72};
    Buf<float> weights{72},logits{8*256+8};
    Buf<unsigned> counter{1};
    gpu::Facts facts{};
    gpu::Paths paths{};
    cudaStream_t stream{};
    Fixture(){
        ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        facts.has_l2_evict_first=true;
        paths.l2_hints=gpu::L2HintMode::evict_first;
        for(auto& v:w.h)v=uint16_t((rnd()&0x83ff)|0x3c00);
        for(auto& v:input.h)v=uint16_t((rnd()&0x83ff)|0x3c00);
        // Exercise ties at every rank, a repeated non-maximal group,
        // signed zeros, small exponents and strictly decreasing scores.
        for(int i=0;i<stride;i++){
            w.h[i]=0;
            w.h[stride+i]=0x3f80;
            w.h[2*stride+i]=uint16_t(0x3c00+(i/2048)%3);
            w.h[3*stride+i]=uint16_t((i&1)<<15);
            w.h[4*stride+i]=uint16_t(1+rnd()%0x200u);
            w.h[5*stride+i]=uint16_t(0x4020-i/2048);
        }
        w.put();input.put();
        counter.h[0]=0xffffff80u;counter.put();ok(cudaDeviceSynchronize());
    }
    ~Fixture(){cudaStreamDestroy(stream);}
    void once(int m,int i,bool extra_row){
        auto* v=w.d+(i%copies)*stride;
        kernels::dense::Router p{};
        p.x_bf16=input.d;p.w_bf16=v;
        p.m=m;p.hidden=2048;p.experts=256;p.top_k=8;
        p.idx=ix.d;p.wts=weights.d;p.use_softmax=true;
        p.workspace={logits.d,size_t(m)*256*4,counter.d,4};
        if(extra_row){p.extra_row_w_bf16=v+256*2048;p.extra_row_out_bf16=extra.d;}
        kernels::dense::router(p,facts,paths,stream);
    }
    Snapshot capture(int m,int i,bool extra_row){
        ok(cudaMemsetAsync(logits.d,0xd3,logits.h.size()*4,stream));
        ok(cudaMemsetAsync(weights.d,0xd3,weights.h.size()*4,stream));
        ok(cudaMemsetAsync(ix.d,0xd3,ix.h.size()*4,stream));
        ok(cudaMemsetAsync(extra.d,0xd3,extra.h.size()*2,stream));
        once(m,i,extra_row);
        ok(cudaStreamSynchronize(stream));
        logits.read();weights.read();ix.read();extra.read();
        return {logits.h,weights.h,ix.h,extra.h};
    }
    std::vector<Snapshot> measure(bool native){
        ada89::select(native?"auto":"packed");
        require(ada89::ready(),"SM89 required");
        std::vector<Snapshot> records;
        const int steps=24;
        for(int i=0;i<steps;i++)for(bool tap:{true,false})for(int m=1;m<=8;m++){
            auto r=capture(m,i,tap);
            if(i==0 || i==1){
                for(int j=0;j<8*m;++j)require(r.index[j]==j%8,"tie order not preserved");
            }
            records.push_back(std::move(r));
        }
        require(ada89::stats().route_executions==(native?steps*6u:0u),"routing dispatch count");
        return records;
    }
    double bench(bool native,int m){
        ada89::select(native?"auto":"packed");require(ada89::ready(),"SM89 required");
        cudaGraph_t g{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<copies;i++)once(m,i,true);
        ok(cudaStreamEndCapture(stream,&g));ok(cudaGraphInstantiate(&exec,g,0));
        cudaEvent_t start,stop;
        ok(cudaEventCreate(&start));ok(cudaEventCreate(&stop));
        for(int j=0;j<2;j++)ok(cudaGraphLaunch(exec,stream));
        std::vector<float> us;
        for(int i=0;i<9;i++){
            ok(cudaEventRecord(start,stream));
            for(int x=0;x<4;x++)ok(cudaGraphLaunch(exec,stream));
            ok(cudaEventRecord(stop,stream));ok(cudaEventSynchronize(stop));float ms;
            ok(cudaEventElapsedTime(&ms,start,stop));us.push_back(ms*250/copies);
        }
        ok(cudaEventDestroy(start));ok(cudaEventDestroy(stop));
        ok(cudaGraphExecDestroy(exec));ok(cudaGraphDestroy(g));
        require(ada89::stats().route_executions==(native?copies*38u:0u),"graph replay count");
        std::sort(us.begin(),us.end());return us[4];
    }
};
}
int main(int argc,char** argv)try{
    ok(cudaSetDevice(0));Fixture f;
    auto base=f.measure(false);auto native=f.measure(true);
    require(base.size()==native.size(),"missing cases");
    size_t values=0;
    for(size_t i=0;i<base.size();++i){
        auto& a=base[i];auto& b=native[i];
        require(a.index==b.index,"selected expert mismatch");
        require(a.extra==b.extra,"shared routing mismatch");
        require(!std::memcmp(a.score.data(),b.score.data(),a.score.size()*4),"score or guard mismatch");
        require(!std::memcmp(a.weight.data(),b.weight.data(),a.weight.size()*4),"weight or guard mismatch");
        values+=a.score.size()+a.weight.size()+a.index.size()+a.extra.size();
    }
    std::printf("Passed %zu routing cases, %zu values including padding match bitwise\n",base.size(),values);
    if(argc>1 && std::string(argv[1])=="bench")for(int m:{4,6,8}){
        auto ref=f.bench(false,m);auto test=f.bench(true,m);
        std::printf("m=%d base=%.4f native=%.4f ratio=%.3f\n",m,ref,test,ref/test);
    }
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}

