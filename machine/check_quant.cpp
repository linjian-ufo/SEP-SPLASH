// SM89 512-lane activation quantization vs the Seppia warp path.
#include "native89.hpp"
#include "prompt_plan.hpp"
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

}
int main()try{
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    size_t total=0;
    for(int n:{128,513,8192,16384}){
        constexpr int k=8192;
        const size_t size=size_t(n)*k;
        Buf<uint16_t> x(size);Buf<uint8_t> a(size),b(size);Buf<float> da(n),db(n);
        for(auto& v:x.h)v=uint16_t((rnd()&0x87ffu)|0x3800u);
        for(int j=0;j<k;j++)x.h[j]=(j&1)?0:0x8000u;
        for(int j=0;j<k;j++)x.h[k+j]=uint16_t(j&0x7ff);
        x.put();
        for(bool hw:{false,true}){
            ada89::select(hw?"auto":"off");
            require(ada89::ready()==hw && ada89::prompt_plan()==hw,"quantization mode");
            kernels::dense::quantize_act_fp8(x.d,n,k,hw?b.d:a.d,hw?db.d:da.d,nullptr);
            ok(cudaDeviceSynchronize());
        }
        a.read();b.read();da.read();db.read();
        require(a.h==b.h,"activation codes");
        require(!std::memcmp(da.h.data(),db.h.data(),n*sizeof(float)),"activation scales");
        total+=size;
    }
    std::printf("Passed 4 FP8 quantization sizes, %zu bytes and %zu scales identical\n",total,total/8192);
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
