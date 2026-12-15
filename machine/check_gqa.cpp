// Compare the fused FP8 attention path with the original CUDA path.
// Exercise mixed dense/sparse batches, partial groups and strides.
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
struct Fixture {
    static constexpr int N=524288, M=8192;
    Buf<uint16_t> q{M*4096},gate{M*4096*2},out{M*4096};
    Buf<uint8_t> k{N*512},v{N*512};
    Buf<int> ids{M*512};
    GqaPrefill args{};
    size_t checked=0,cases=0;
    void mode(bool on){
        ada89::select(on?"auto":"packed");
        require(ada89::ready(),"SM89 required");
    }
    cudaStream_t stream{};
    Fixture(){
        for(auto& x:q.h)x=uint16_t((rnd()&0x83ff)|0x3c00);
        for(auto& x:gate.h)x=uint16_t((rnd()&0x83ff)|0x3c00);
        for(auto& x:k.h)x=uint8_t((rnd()&0x80)|((rnd()&63)+8));
        for(auto& x:v.h){x=uint8_t(rnd());if((x&127)==127)x=0;}
        q.put();gate.put();k.put();v.put();
        args.q=q.d;args.format=kv::Format::fp8;args.k_cache=k.d;args.v_cache=v.d;
        args.selected_blocks=ids.d;args.top_blocks=512;args.out=out.d;
        ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Fixture(){cudaStreamDestroy(stream);}
    void setup(int len,int m,int stride,int kind){
        args.tokens=m;args.pos0=len-m;args.kv_len=len;
        args.gate=stride?gate.d:nullptr;
        args.gate_head_stride=256*stride;args.gate_row_stride=4096*stride;
        args.scale=kind==2?0.021f:0;
        for(int i=0;i<m;i++){
            const int n=(args.pos0+i+1)/4;
            for(int j=0;j<512;j++){
                int b=int(rnd()%n);
                if(kind==1)b=(j*7+i/32)%n;
                if(kind==2&&rnd()%7==0)b=-1;
                if(kind==3&&j<384)b=(j*151+i/128)%n;
                if(kind==4&&j>=4)b=-1;
                if(kind==5)b=-1;
                ids.h[512*i+j]=b;
            }
        }
        ids.put();ok(cudaDeviceSynchronize());
    }
    void go(int v){
        (void)v;
        gqa_prefill(args,stream);
    }
    void test(int n,int m,int stride,int kind){
        setup(n,m,stride,kind);
        auto calc=[&](int v){
            mode(v>0);
            ok(cudaMemsetAsync(out.d,0x75,(m+1)*4096*sizeof(uint16_t),stream));
            go(v);ok(cudaStreamSynchronize(stream));
            auto state=ada89::stats();
            if(state.attention_executions!=unsigned(v&&args.top_blocks==512&&n>2048)){
                std::fprintf(stderr,"dispatch case %zu n=%d m=%d v=%d mode=%s rows=%d read=%u sha=%s\n",
                     cases,n,m,v,state.mode,args.top_blocks,state.attention_executions,state.sha);
                throw std::runtime_error("incorrect attention dispatch");
            }
            std::vector<uint16_t> got((m+1)*4096);
            ok(cudaMemcpy(got.data(),out.d,got.size()*sizeof(uint16_t),cudaMemcpyDeviceToHost));
            return got;
        };
        auto ref=calc(0);
        {
            const int v=1;
            auto now=calc(v);
            int errors=0;
            for(int i=0;i<(m+1)*4096;i++){
                if(now[i]!=ref[i]){
                    if(!errors)std::fprintf(stderr,"v%d n%d m%d s%d k%d row%d col%d ref %04x got %04x\n",v,n,m,stride,kind,i/4096,i%4096,ref[i],now[i]);
                    ++errors;
                }
            }
            if(errors){std::fprintf(stderr,"%d/%d mismatches\n",errors,m*4096);throw std::runtime_error("GQA mismatch");}
            require(now==ref,"different sparse outputs");
            checked+=size_t(m)*4096;cases++;
        }
    }
    double measure(int v){
        mode(v>0);
        cudaGraph_t g{};cudaGraphExec_t exec{};
        ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<4;i++)go(v);
        ok(cudaStreamEndCapture(stream,&g));ok(cudaGraphInstantiate(&exec,g,0));
        cudaEvent_t start,stop;
        ok(cudaEventCreate(&start));ok(cudaEventCreate(&stop));
        std::vector<float> us;
        for(int i=0;i<8;i++){
            ok(cudaEventRecord(start,stream));ok(cudaGraphLaunch(exec,stream));
            ok(cudaEventRecord(stop,stream));ok(cudaEventSynchronize(stop));float ms;
            ok(cudaEventElapsedTime(&ms,start,stop));if(i)us.push_back(ms*250);
        }
        ok(cudaEventDestroy(start));ok(cudaEventDestroy(stop));ok(cudaGraphExecDestroy(exec));ok(cudaGraphDestroy(g));
        require(ada89::stats().attention_executions==unsigned(v?32:0),"replay counter mismatch");
        std::sort(us.begin(),us.end());return us[3]/args.tokens;
    }
};
}
int main(int argc,char** argv)try{
    ok(cudaSetDevice(0));Fixture f;
    for(int m:{2,7,32,113})for(int k=0;k<=5;k++){
        f.test(524288-k%4,m,k%3,k);
        f.test(2049+k%2,m,1,k);
        f.test(24579+k,m,2,k);
    }
    f.test(2048,12,1,3);
    f.args.top_blocks=256;
    // Use the first half of the selected indices in this fallback test.
    f.test(524280,16,2,4);
    f.args.top_blocks=512;
    f.test(524288,2048,2,3);
    if(argc>1&&std::string(argv[1])=="bench"){
        std::puts("n,locality,reference_us,native_us,ratio");
        for(int n:{65536,262144,524288})for(int k:{1,3,0}){
            int m=(n==262144?8192:2048);
            f.setup(n,m,1,k);
            double a=f.measure(0),b=f.measure(1);
            std::printf("%d,%d,%.5f,%.5f,%.3f\n",n,k,a,b,a/b);
        }
    }
    // Include all FP8 codes, also reserved codes and signed zero.
    for(size_t i=0;i<(1u<<22);i++){
        f.k.h[i]=uint8_t(rnd());f.v.h[i]=uint8_t(rnd());
    }
    f.k.put();f.v.put();
    for(int k=0;k<5;k++)f.test(8192,64,k%3,k);
    std::printf("Passed %zu sparse attention cases, %zu values match bitwise\n",f.cases,f.checked);
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
