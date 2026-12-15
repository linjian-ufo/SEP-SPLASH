// Verify score buffers, selected indices, counts and guards on SM89.
#include "native89.hpp"
#include "qsa.hpp"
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

using namespace seppia::kernels::attn;
size_t scores_checked=0,indices_checked=0,tree_calls=0;
struct Capture {
    Buf<unsigned char> scratch;
    Buf<int> blocks{8*512},counts{8};
    Capture(int m,int cap):scratch(qsa_index_select_scratch_bytes(m,cap)){}
    void setup(QsaIndexSelect& args){
        ok(cudaMemset(scratch.d,0xd3,scratch.h.size()));
        ok(cudaMemset(blocks.d,0xd3,blocks.h.size()*sizeof(int)));
        ok(cudaMemset(counts.d,0xd3,counts.h.size()*sizeof(int)));
        args.scratch=scratch.d;
        args.scratch_bytes=scratch.h.size();
        args.selected_blocks=blocks.d;
        args.selected_counts=counts.d;
    }
};
struct Fixture {
    static constexpr int N=131072;
    Buf<uint16_t> q{8*512};
    Buf<uint8_t> k{N*128};
    Buf<int64_t> pos{1};
    QsaIndexSelect args{};
    Fixture(){
        for(auto& v:q.h)v=uint16_t((rnd()&0x83ff)|0x3c00);
        for(auto& v:k.h){v=uint8_t(rnd());if((v&127)==127)v=0;}
        q.put();k.put();
        args.q_idx=q.d;args.k_pool_fp8=k.d;args.q_heads=4;args.head_dim=128;
        args.compress_ratio=4;args.budget_tokens=2048;args.pos_dev=pos.d;
        args.tree_mode=true;args.sort_output=false;
    }
    void load(const char* mode){
        ada89::select(mode);
        require(ada89::ready(),"SM89 required");
    }
    void test(int m,int cap,int where,bool sorted){
        args.m=m;args.max_blocks=cap;args.sort_output=sorted;
        pos.h[0]=where;pos.put();
        Capture a(m,cap),b(m,cap);
        a.setup(args);
        load("packed"); // no specialized score dispatch, stock CUDA
        qsa_index_select(args,nullptr);
        ok(cudaDeviceSynchronize());
        require(!ada89::stats().qsa_executions,"invalid reference");
        load("qsa");
        b.setup(args);
        qsa_index_select(args,nullptr);
        ok(cudaDeviceSynchronize());
        const auto status=ada89::stats();
        require(status.qsa_executions==1,"score path not invoked");
        const bool eligible=!sorted && where/4>65536 && cap>65536 && !(cap&3);
        require(status.tree_executions<=(eligible?1u:0u),"unexpected tree dispatch");
        tree_calls+=status.tree_executions;
        a.scratch.read();b.scratch.read();
        a.blocks.read();b.blocks.read();
        a.counts.read();b.counts.read();
        const size_t bytes=size_t(cap)*m*sizeof(float);
        if(std::memcmp(a.scratch.h.data(),b.scratch.h.data(),bytes)){
            for(size_t i=0;i<bytes;i++){
                if(a.scratch.h[i]!=b.scratch.h[i]){
                    std::fprintf(stderr,"m=%d pos=%d byte=%zu\n",m,where,i);break;
                }
            }
            throw std::runtime_error("score mismatch");
        }
        require(a.counts.h==b.counts.h,"selected count mismatch");
        require(a.blocks.h==b.blocks.h,"index buffer or guard mismatch");
        for(int row=0;row<m;row++){
            int n=a.counts.h[row];
            require(n>=0&&n<=512,"invalid top-k");
            const auto first=a.blocks.h.begin()+512*row;
            require(std::equal(first,first+n,b.blocks.h.begin()+512*row),"selected block mismatch");
            indices_checked+=n;
        }
        scores_checked+=size_t(m)*std::min(cap,where/4);
    }
    float bench(int m,bool native) {
        load(native?"auto":"packed");
        args.m=m;args.max_blocks=N;args.sort_output=false;
        pos.h[0]=N*4-9;pos.put();
        Capture a(m,N);a.setup(args);
        cudaStream_t stream{};ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        ok(cudaDeviceSynchronize());
        cudaGraph_t g{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<20;j++)qsa_index_select(args,stream);
        ok(cudaStreamEndCapture(stream,&g));
        ok(cudaGraphInstantiate(&exec,g,0));
        ok(cudaGraphLaunch(exec,stream));
        cudaEvent_t begin{},end{};ok(cudaEventCreate(&begin));ok(cudaEventCreate(&end));
        std::vector<float> times;
        for(int epoch=0;epoch<7;epoch++){
            ok(cudaEventRecord(begin,stream));
            for(int i=0;i<4;i++)ok(cudaGraphLaunch(exec,stream));
            ok(cudaEventRecord(end,stream));ok(cudaEventSynchronize(end));
            float dt=0;ok(cudaEventElapsedTime(&dt,begin,end));times.push_back(1000*dt/80);
        }
        ok(cudaEventDestroy(begin));ok(cudaEventDestroy(end));
        ok(cudaGraphExecDestroy(exec));ok(cudaGraphDestroy(g));ok(cudaStreamDestroy(stream));
        auto st=ada89::stats();
        require(st.qsa_executions==(native?580u:0u),"graph dispatch count");
        require(st.tree_executions==0u || st.tree_executions==580u,"tree replay count");
        std::sort(times.begin(),times.end());return times[3];
    }
};
}
int main(int argc,char** argv)try{
    ok(cudaSetDevice(0));Fixture f;
    int tests=0;
    for(int m=2;m<=8;m++) {
        for(auto [cap,position]:std::vector<std::pair<int,int>>{
                    {515,2051},{515,2059},{4081,16324},{16384,2381},{16391,65561},
                    {131072,0},{131072,2052},{131072,65539},{131072,524279},{131072,524288}}){
            f.test(m,cap,position,tests%2==1);tests++;
        }
    }
    for(int m:{2,3,4,5,6,7,8}){
        for(int pos:{262143,262144,262148,262152,348171,523047,524277,524288}){
            f.test(m,131072,pos,false);++tests;
        }
        f.test(m,98908,395629,false);++tests;
        f.test(m,98305,381118,false);++tests;
    }
    require(tree_calls>0,"threshold selector not exercised");
    const auto used=tree_calls;
    auto original=f.k.h;
    for(int kind=0;kind<4;kind++){
        for(size_t i=0;i<f.k.h.size();++i){
            const int b=int(i/128);
            f.k.h[i]=kind==0?0:kind==1?0x38:kind==2?uint8_t((i%263)&0x7e):
                     ((b%255)==0?original[i]:0);
        }
        f.k.put();ok(cudaDeviceSynchronize());
        for(int m:{4,6,8}){f.test(m,131072,524279,false);++tests;}
        if(!kind)require(tree_calls==used,"unhandled flat histogram");
    }
    f.k.h=std::move(original);f.k.put();ok(cudaDeviceSynchronize());
    std::printf("Parallel tree selection executed %zu times\n",tree_calls);
    std::printf("Passed %d QSA cases, %zu scores bitwise and %zu selected indices equal\n",
                tests,scores_checked,indices_checked);
    if(argc>1&&std::string(argv[1])=="bench"){
        std::puts("QSA warm full selector, 524279 tokens, m,reference_us,native_us,ratio");
        for(int m:{2,4,6,8}){
            float t=f.bench(m,false),s=f.bench(m,true);
            std::printf("%d,%.3f,%.3f,%.4f\n",m,t,s,t/s);
        }
    }
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
