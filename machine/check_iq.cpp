// Bitwise IQ4_XS comparison against the unmodified MoE dispatch.
// Synthetic top-8 routing rotates experts across launches to avoid measuring
// only a repeatedly cached 8-expert subset. No model files are accessed.
#include "native89.hpp"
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
constexpr int H=2048,K=512,E=256,T=8,N=8;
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

struct Fixture {
    Device<uint8_t> w{size_t(E)*2*K*H/256*136};
    Device<uint16_t> x{H*N},act{T*K*N};
    Device<int> indices{T*N};
    Expert e{};
    explicit Fixture(){
        e.gate_up=GateUpLayout::split;
        e.w13=w.d;
        e.w13_format=ExpertFormat::iq4_xs;
        std::vector<uint8_t> line(136*8192);
        for(size_t offset=0;offset<w.n;offset+=line.size()){
            for(size_t j=0;j<line.size();j+=136) {
                for(int i=0;i<34;i++){
                    unsigned v=rng();
                    std::memcpy(line.data()+j+4*i,&v,4);
                }
                const uint16_t h=uint16_t((rng()&0x8000u)|((rng()%8192)+512));
                std::memcpy(line.data()+j,&h,2);
            }
            ok(cudaMemcpy(w.d+offset,line.data(),line.size(),cudaMemcpyHostToDevice));
        }
    }
    void check() {
        struct Case {std::vector<int> idx;std::vector<uint16_t> values,ref;int m;};
        std::vector<Case> tests;
        for(int i=0;i<64;i++)for(int m=1;m<=8;m++){
            std::vector<int> plan(T*N);
            for(int r=0;r<N;r++)for(int j=0;j<T;j++){
                int k;
                switch(i%8){
                case 0:k=j+r*T;break;
                case 1:k=j;break;
                case 2:k=j+3*r;break;
                case 3:k=(j<4?j:j+4*r);break;
                case 4:k=0;break; // repeated parts of the 64-bit route mask
                case 5:k=r;break;
                case 6:k=int(rng()%256);break;
                default:k=j+(r>>1)*7;
                }
                plan[T*r+j]=(73*k+59*i+11)&255;
            }
            std::vector<uint16_t> values(H*N);
            for(auto& v:values)v=bf(i%7 ? rnd() : (i%2 ? 0.f : float(int(rng()%3)-1)));
            tests.push_back({plan,values,{},m});
        }
        for(bool test:{false,true}){
            ada89::select(test?"auto":"packed");
            require(ada89::ready(),"SM89 device required");
            unsigned n=0;
            for(auto& c:tests) {
                indices.put(c.idx);x.put(c.values);
                ok(cudaMemset(act.d,0xcc,act.n*sizeof(uint16_t)));
                moe::up(x.d,c.m,indices.d,e,act.d,policy,nullptr,shape);
                if(test){
                    if(c.m>=2)n++;
                    compare("IQ4_XS",act.get(act.n),c.ref);
                }else c.ref=act.get(act.n);
            }
            require(ada89::stats().iq_executions==n,"wrong IQ dispatch count");
        }
        std::printf("SM89 SHA %s\n",ada89::stats().sha);
        std::printf("%zu IQ4_XS checks, %zu values incl. padding agree\n",tests.size(),inspected);
    }
};
}
int main() try {
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    cudaDeviceProp info{};ok(cudaGetDeviceProperties(&info,0));
    policy.sms=info.multiProcessorCount;
    policy.smem_block_optin_bytes=int(info.sharedMemPerBlockOptin);
    Fixture f;f.check();
    ada89::close();
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
