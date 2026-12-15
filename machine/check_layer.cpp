// Bitwise differential tests and optional CUDA-event microbenchmarks.
// Synthetic top-8 routing rotates experts across launches to avoid measuring
// only a repeatedly cached 8-expert subset. No model files are accessed.
#include "native89.hpp"
#include "prefill.hpp"
#include "kernels/moe/moe.h"
#include <vector>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <bit>
#include <cstdint>
using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::kernels::moe;
namespace {
constexpr int H=2048,K=512,E=256,T=8,N=520;
constexpr Shape shape{H,K,E,T,false};
LaunchPolicy policy{89,114,101376,true,false,false,true,false,true,false};
void ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class A>
struct Device {
    size_t n; A* d{};
    explicit Device(size_t count):n(count){ok(cudaMalloc(&d,n*sizeof(A)));zero();}
    ~Device(){cudaFree(d);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void zero(){ok(cudaMemset(d,0,n*sizeof(A)));}
    void put(const std::vector<A>& a){
        require(a.size()<=n,"overflow");ok(cudaMemcpy(d,a.data(),a.size()*sizeof(A),cudaMemcpyHostToDevice));
    }
    std::vector<A> get(size_t len)const{
        require(len<=n,"overflow");std::vector<A> a(len);ok(cudaMemcpy(a.data(),d,len*sizeof(A),cudaMemcpyDeviceToHost));
        return a;
    }
    void clone(const Device& a){require(n==a.n,"size");ok(cudaMemcpy(d,a.d,n*sizeof(A),cudaMemcpyDeviceToDevice));}
};
unsigned state=0x65a189cd;
unsigned rng(){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
float rnd(){return (int(rng()%2049)-1024)*0.0005f;}
uint16_t bf(float x){
    unsigned b=std::bit_cast<unsigned>(x);return uint16_t((b+0x7fffu+((b>>16)&1u))>>16);
}
void fill(Device<uint8_t>& w) {
    std::vector<uint8_t> line(34*32768);
    for(size_t offset=0;offset<w.n;offset+=line.size()){
        for(size_t j=0;j<line.size();j+=34){
            // Includes negative, fractional, and very small scales.
            const uint16_t h=uint16_t((rng()&0x8000u)|((rng()%8192)+2048));
            std::memcpy(line.data()+j,&h,2);
            for(int i=0;i<8;i++){
                unsigned t=rng();
                std::memcpy(line.data()+j+2+4*i,&t,4);
            }
        }
        ok(cudaMemcpy(w.d+offset,line.data(),std::min(line.size(),w.n-offset),cudaMemcpyHostToDevice));
    }
}
template<class A> void fill_vec(Device<A>& dev){
    std::vector<A> h(dev.n);
    for(auto& v:h) {
        if constexpr(std::is_same_v<A,uint16_t>)v=bf(rnd());
        else v=rnd();
    }
    dev.put(h);
}
size_t inspected=0;
template<class A> void compare(const char* what,const std::vector<A>& a,const std::vector<A>& b) {
    require(a.size()==b.size(),"count mismatch");
    if(std::memcmp(a.data(),b.data(),a.size()*sizeof(A))){
        int errors=0;
        for(size_t i=0;i<a.size();i++)if(std::memcmp(&a[i],&b[i],sizeof(A))){
            if(errors++<3)std::fprintf(stderr,"%s [%zu] %+g != %+g\n",what,i,double(a[i]),double(b[i]));
        }
        std::fprintf(stderr,"Errors %d / %zu\n",errors,a.size());
        throw std::runtime_error(what);
    }
    inspected+=a.size();
}
struct Result {
    std::vector<uint16_t> up;
    std::vector<float> down,state,hist;
    void check(const Result& b)const{
        compare("gate-up",up,b.up);compare("down",down,b.down);
        compare("state",state,b.state);compare("hist",hist,b.hist);
    }
};
struct Fixture {
    const WorkspaceBytes need=workspace_bytes(policy,8,N,shape);
    Device<uint8_t> scratch{need.scratch_bytes};
    Device<uint32_t> counts{need.counter_bytes/4};
    Workspace ws{scratch.d,scratch.n,counts.d,counts.n*4};
    Device<uint8_t> raw_up{size_t(E)*2*K*H/32*34},raw_dn{size_t(E)*K*H/32*34};
    Device<uint8_t> alt_up{raw_up.n},alt_dn{raw_dn.n};
    Device<uint16_t> x{H*N},act{T*K*N},proj{T*H*N};
    Device<int> indices{T*N};
    Device<float> weight{T*8},out{H*8},cw{H*4},old{H*3},st{H*3},history{H*8};
    Device<uint8_t> ancestry{8};
    Expert raw{},alt{};
    Fixture() {
        fill(raw_up);fill(raw_dn);alt_up.clone(raw_up);alt_dn.clone(raw_dn);
        raw.gate_up=GateUpLayout::split;
        raw.w13=raw_up.d;raw.w2=raw_dn.d;
        raw.w13_format=raw.w2_format=ExpertFormat::q8_0;
        alt=raw;alt.w13=alt_up.d;alt.w2=alt_dn.d;
        ada89::pack(alt,nullptr);
        require(alt.w13_scale && alt.w2_scale,"packing not enabled");
        ada89::pack(alt,nullptr); // repeated requests must be harmless
        fill_vec(x);fill_vec(weight);fill_vec(cw);fill_vec(old);
        ancestry.put({1,3,7,11,19,39,75,151});
    }
    void routes(int kind) {
        std::vector<int> plans(indices.n);
        for(int i=0;i<N;i++)for(int j=0;j<T;j++){
            int r=i%8;
            int k=kind==0 ? j+8*r : kind==1 ? j : kind==2 ? r*3+j : (j<3?j:3+r*5+j-3);
            plans[i*T+j]=((i/8)*47+13+73*k)&255;
        }
        indices.put(plans);
    }
    void gate(const Expert& e,int m,int r=0) {
        moe::up(x.d,m,indices.d+64*(r%64),e,act.d,policy,nullptr,shape);
    }
    void project(const Expert& e,int m,int conv,int r=0) {
        moe::down_tree(act.d,m,indices.d+64*(r%64),weight.d,e,conv?cw.d:nullptr,conv?st.d:nullptr,
            out.d,conv?history.d:nullptr,conv==2?ancestry.d:nullptr,ws,policy,nullptr,shape);
    }
    Result calc(const Expert& e,int m,int conv,int r=0) {
        st.clone(old);history.zero();out.zero();act.zero();
        gate(e,m,r);project(e,m,conv,r);
        return {act.get(m*T*K),out.get(m*H),st.get(3*H),history.get(m*H)};
    }
    void prefill(int n) {
        auto w=bind_route_work(ws,n,shape);
        moe::route(indices.d,n,w,nullptr);
        auto run=[&](const Expert& e) {
            act.zero();proj.zero();
            moe::wgemm_gate_up(e,x.d,n,w,act.d,policy,nullptr);
            moe::wgemm_down(e,act.d,n,w,proj.d,policy,nullptr);
            return std::make_pair(act.get(n*T*K),proj.get(n*T*H));
        };
        auto a=run(raw),b=run(alt);
        compare("prefill up",a.first,b.first);compare("prefill down",a.second,b.second);
    }
    void check() {
        for(int kind=0;kind<4;kind++){
            routes(kind);
            for(int m=1;m<=8;m++)for(int conv=0;conv<3;conv++) {
                int r=(m*7+kind*3+conv)%64;
                auto a=calc(raw,m,conv,r);
                for(int grid:{0,13,64}){
                    ada89::grid(grid,grid);
                    auto b=calc(alt,m,conv,r);
                    a.check(b);
                }
            }
        }
        ada89::grid(0,0);
        for(int n:{12,65,256,520})prefill(n);
        auto c=counts.get(counts.n);
        require(std::all_of(c.begin(),c.end(),[](auto i){return i==0;}),"stale completion counter");
        auto a=ada89::stats();
        std::printf("Inspected %zu values, 288 decode cases and 4 prompt sizes match bitwise. Native calls %u / %u.\n",inspected,a.up_executions,a.down_executions);
        const bool off=!std::strcmp(a.mode,"packed");
        require(a.up_executions==(off?0:288) && a.down_executions==(off?0:288),"unexpected dispatch count");
        require(a.auxiliary_executions==(off?0:8),"unexpected prefill count");
    }
    template<class F> float median(F fn,int reps=64,int samples=5) {
        cudaEvent_t a{},b{};
        ok(cudaEventCreate(&a));ok(cudaEventCreate(&b));
        std::vector<float> us;
        for(int j=0;j<10;j++)fn(j);
        for(int s=0;s<samples;s++){
            ok(cudaEventRecord(a));
            for(int j=0;j<reps;j++)fn(j+11*s);
            ok(cudaEventRecord(b));ok(cudaEventSynchronize(b));float ms;
            ok(cudaEventElapsedTime(&ms,a,b));us.push_back(ms*1000/reps);
        }
        ok(cudaEventDestroy(a));ok(cudaEventDestroy(b));std::sort(us.begin(),us.end());
        return us[samples/2];
    }
    void prompt_bench(){
        // Include both underfilled routes and full prompt chunks.
        constexpr int limit=16384;
        Device<int> idx{limit*T};
        Device<uint16_t> input{limit*H},gate_out{limit*K*T},down_out{limit*H*T};
        Device<uint8_t> buf{route_scratch_bytes(limit,shape)};
        Workspace wk{buf.d,buf.n,nullptr,0};
        fill_vec(input);
        std::vector<int> host(idx.n);
        for(int i=0;i<limit;i++){
            int base=rng()&255,step=rng()|1;
            for(int j=0;j<T;j++)host[i*T+j]=(base+(step&255)*j)&255;
        }
        idx.put(host);
        std::puts("n,up_ref_us,down_ref_us,up_sm89_us,down_sm89_us");
        for(int n:{16,64,256,512,513,1024,4096,8192,16384}){
            auto w=bind_route_work(wk,n,shape);
            moe::route(idx.d,n,w,nullptr);
            auto invoke=[&](const Expert& e,bool up) {
                if(up)moe::wgemm_gate_up(e,input.d,n,w,gate_out.d,policy,nullptr);
                else moe::wgemm_down(e,gate_out.d,n,w,down_out.d,policy,nullptr);
            };
            for(bool up:{true,false}){
                auto& bufp=up?gate_out:down_out;
                const size_t nn=size_t(n)*T*(up?K:H);
                bufp.zero();invoke(raw,up);auto a=bufp.get(nn);
                bufp.zero();invoke(alt,up);auto b=bufp.get(nn);
                compare(up?"large gate":"large down",a,b);
            }
            const int reps=n>=4096?8:30;
            std::printf("%d",n);
            for(bool machine:{false,true})for(bool up:{true,false}){
                const auto us=median([&](int){invoke(machine?alt:raw,up);},reps,3);
                std::printf(",%.3f",us);
            }
            std::puts("");std::fflush(stdout);
        }
        std::printf("Total differential comparisons %zu\n",inspected);
    }
    void bench(bool sweep) {
        std::puts("kind,m,gy,up_us,down_us");
        for(int kind:{3,0,2,1}) {
            if(sweep && kind!=3 && kind!=2)continue;
            routes(kind);
            for(int m:{1,2,3,4,5,6,7,8}){
                auto pair=[&](const Expert& e,int gy){
                    const float a=median([&](int j){gate(e,m,j);});
                    const float b=median([&](int j){project(e,m,0,j);});
                    std::printf("%d,%d,%d,%.3f,%.3f\n",kind,m,gy,a,b);
                };
                pair(raw,-1);
                for(int gy:{0,3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,22,24,28,32,40,48,56,64}) {
                    if(gy>m*8 || (!sweep&&gy))continue;
                    ada89::grid(gy,gy);pair(alt,gy);
                }
                std::fflush(stdout);
            }
        }
    }
};
}
int main(int argc,char** argv) try {
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    const std::string cmd=argc>1?argv[1]:"check";
    ada89::select(cmd=="packed"?"packed":"auto");
    require(ada89::ready(),"SM89 device required");
    cudaDeviceProp info{};ok(cudaGetDeviceProperties(&info,0));
    policy.sms=info.multiProcessorCount;
    policy.smem_block_optin_bytes=int(info.sharedMemPerBlockOptin);
    std::printf("SM89 SHA %s / %d SM / %zu B shared\n",ada89::stats().sha,policy.sms,info.sharedMemPerBlockOptin);
    {
        Fixture f;f.check();
        if(cmd=="bench" || cmd=="sweep")f.bench(cmd=="sweep");
        if(cmd=="prompt")f.prompt_bench();
    }
    ada89::close();
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}

