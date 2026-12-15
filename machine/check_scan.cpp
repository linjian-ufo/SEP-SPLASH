// SM89 sparse prefill vs the original CUDA path. Check every bit of
// all scores (including unused sentinel cells), sorted block IDs, counts,
// fallback shapes and tie cases.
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
size_t scores_checked=0,indices_checked=0;
struct Capture {
    Buf<unsigned char> scratch;
    Buf<int> blocks{224*512},counts{224};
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
    Buf<uint16_t> q{224*512};
    Buf<uint8_t> k{N*128};
    int trials=0;
    QsaIndexSelect args{};
    Fixture(){
        for(auto& v:q.h)v=uint16_t((rnd()&0x83ff)|0x3c00);
        for(auto& v:k.h){v=uint8_t(rnd());if((v&127)==127)v=0;}
        q.put();k.put();
        args.q_idx=q.d;args.k_pool_fp8=k.d;args.q_heads=4;args.head_dim=128;
        args.compress_ratio=4;args.budget_tokens=2048;args.pos_dev=nullptr;
        args.tree_mode=false;args.sort_output=true;
    }
    void load(const char* mode){
        ada89::select(mode);
        require(ada89::ready(),"SM89 required");
    }
    void test(int m,int cap,int left=0,bool sorted=true,int budget=2048,bool count=true){
        args.m=m;args.max_blocks=cap;args.budget_tokens=budget;
        args.pos0=cap*4-m-left;args.sort_output=sorted;
        require(args.pos0>=0&&cap<=N&&m<=224,"bad test configuration");
        Capture a(m,cap),b(m,cap);
        auto run=[&](Capture& c,const char* mode){
            load(mode);
            c.setup(args);
            if(!count)args.selected_counts=nullptr;
            qsa_index_select(args,nullptr);
            ok(cudaDeviceSynchronize());
            c.scratch.read();c.blocks.read();c.counts.read();
            auto status=ada89::stats();
            bool special=status.scan_executions && sorted && args.pos0>=8192 &&
                         cap>=2048 && cap%4==0 && budget==2048;
            require(status.select_executions==unsigned(special),"wrong selector dispatch");
            return status.scan_executions;
        };
        require(!run(a,"packed"),"reference ran native scan");
        require(run(b,"auto")==unsigned(m>=32&&cap>=512),"wrong scan dispatch");
        const auto bytes=size_t(cap)*m*sizeof(float);
        if(std::memcmp(a.scratch.h.data(),b.scratch.h.data(),bytes)){
            for(size_t i=0;i<bytes;i++){
                if(a.scratch.h[i]!=b.scratch.h[i]){
                    std::fprintf(stderr,"case=%d m=%d cap=%d row=%zu column=%zu\n",
                                 trials,m,cap,i/4/cap,i/4%cap);break;
                }
            }
            throw std::runtime_error("score mismatch");
        }
        if(a.blocks.h!=b.blocks.h){
            for(size_t i=0;i<a.blocks.h.size();i++){
                if(a.blocks.h[i]!=b.blocks.h[i]){
                    std::fprintf(stderr,"case=%d m=%d cap=%d index=%zu expected=%d actual=%d\n",
                                 trials,m,cap,i,a.blocks.h[i],b.blocks.h[i]);break;
                }
            }
            throw std::runtime_error("indices mismatch");
        }
        require(a.counts.h==b.counts.h,"count mismatch");
        for(int i=0;i<m;i++){
            int visible=int((args.pos0+i+1)/4);
            scores_checked+=visible;indices_checked+=std::min(visible,budget/4);
        }
        trials++;
    }
    void ties(int which){
        for(auto& x:q.h)x=uint16_t(0x3f80);
        for(int r=0;r<N;r++){
            uint8_t val=0;
            // Positive and negative zero, overflow bins, NaN E4M3 codes,
            // and ties that require radix refinement of the bucket.
            switch(which){
                case 1:val=0x80;break;
                case 2:val=0x38;break;
                case 3:val=uint8_t(0x78+r%7);break;
                case 4:val=uint8_t((r%257==0)?0x7f:(r%8?0x10:0x11));break;
                case 5:val=uint8_t(r%12?0:0xff);break;
                case 6:val=uint8_t(r%12?0x81:0x01);break;
                case 7:val=uint8_t(r%13?1:2);break;
                default:break;
            }
            for(int j=0;j<128;j++)k.h[r*128+j]=val;
        }
        if(which==3)for(auto& x:q.h)x=uint16_t(0x4980);
        if(which==7)for(auto& x:q.h)x=uint16_t(0x2f80);
        q.put();k.put();
    }
    double bench(int m,int cap,const char* mode){
        args.m=m;args.max_blocks=cap;args.budget_tokens=2048;
        args.pos0=cap*4-m;args.sort_output=true;
        load(mode);
        Capture c(m,cap);c.setup(args);args.selected_counts=nullptr;
        ok(cudaDeviceSynchronize());
        cudaStream_t stream{};ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        cudaGraph_t g{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<16;i++)qsa_index_select(args,stream);
        ok(cudaStreamEndCapture(stream,&g));ok(cudaGraphInstantiate(&exec,g,0));
        cudaEvent_t start{},stop{};ok(cudaEventCreate(&start));ok(cudaEventCreate(&stop));
        std::vector<float> times;
        for(int i=0;i<8;i++){
            ok(cudaEventRecord(start,stream));ok(cudaGraphLaunch(exec,stream));
            ok(cudaEventRecord(stop,stream));ok(cudaEventSynchronize(stop));float ms;
            ok(cudaEventElapsedTime(&ms,start,stop));if(i)times.push_back(ms*1000/(16*m));
        }
        ok(cudaEventDestroy(start));ok(cudaEventDestroy(stop));
        ok(cudaGraphExecDestroy(exec));ok(cudaGraphDestroy(g));ok(cudaStreamDestroy(stream));
        auto n=ada89::stats().scan_executions;
        require(n==(!std::strcmp(mode,"auto")?128u:0u),"scan graph count");
        require(ada89::stats().select_executions==n,"selector graph count");
        std::sort(times.begin(),times.end());return times[3];
    }
};
}
int main(int argc,char** argv)try{
    ok(cudaSetDevice(0));Fixture f;
    for(int m:{31,32,47,64,65,96,112,128,192,224}){
        f.test(m,1024,45);
        f.test(m,2101,7);
        f.test(m,16384,330);
        f.test(m,24576,27,true,2048,false);
        f.test(m,8196,3,false,1024);
    }
    for(int m:{32,64,96,128})f.test(m,131072);
    f.test(32,510,63,true,1024);f.test(96,30004,1073);f.test(64,131069,6012);
    if(argc>1&&std::string(argv[1])=="bench"){
        for(int cap:{131072,98304,65536,32768,16384})for(int m:{64,96,112,128,160,192,224}){
            auto ref=f.bench(m,cap,"packed"),test=f.bench(m,cap,"auto");
            std::printf("scan %d %d %.4f %.4f %.4f\n",cap,m,ref,test,ref/test);
        }
    }
    for(int i=0;i<8;i++){
        f.ties(i);f.test(64,8192,123);f.test(32,65536,14,true,2048,false);
    }
    std::printf("Passed %d prefill cases, %zu scores bitwise and %zu selected positions equal\n",
                f.trials,scores_checked,indices_checked);
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
