// Exhaust all 63,488 finite FP16 bit patterns and every signed 8-bit code.
#include "native89.hpp"
#include <cuda_runtime_api.h>
#include <bit>
#include <vector>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace seppia;
static void ok(cudaError_t x) {
    if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));
}
static float scale(unsigned h) {
    int e=(h>>10)&31;
    int m=h&1023;
    float v=e?std::ldexp(float(1024+m),e-25):std::ldexp(float(m),-24);
    return h&32768?-v:v;
}
static uint16_t bf16(float x) {
    unsigned b=std::bit_cast<unsigned>(x);
    return uint16_t((b+0x7fffu+((b>>16)&1u))>>16);
}
int main() try {
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    ada89::select("auto");
    if(!ada89::ready())throw std::runtime_error(ada89::stats().status);
    std::cout<<"Loaded native sm_89 "<<ada89::stats().sha<<std::endl;
    constexpr int blocks=65536*8,total=blocks*32;
    std::vector<uint8_t> raw(blocks*34);
    std::vector<uint16_t> ref(total),got(total);
    for(int b=0;b<blocks;b++) {
        uint16_t h=uint16_t(b>>3);
        if((h&0x7c00)==0x7c00)h=0;
        std::memcpy(raw.data()+b*34,&h,2);
        float d=scale(h);
        for(int i=0;i<32;i++) {
            int v=(b&7)*32+i-128;
            raw[b*34+2+i]=uint8_t(v);
            ref[b*32+i]=bf16(v*d);
        }
    }
    void *w{},*out{};
    ok(cudaMalloc(&w,raw.size()));ok(cudaMalloc(&out,total*2));
    for(int cols:{2048,512}) {
        const int rows=total/cols;
        ok(cudaMemcpy(w,raw.data(),raw.size(),cudaMemcpyHostToDevice));
        ok(cudaMemset(out,0x7f,total*2));
        kernels::Expert e{};
        e.gate_up=kernels::GateUpLayout::split;
        if(cols==2048){e.w13=w;e.w13_format=kernels::ExpertFormat::q8_0;}
        else{e.w2=w;e.w2_format=kernels::ExpertFormat::q8_0;}
        ada89::pack(e,nullptr,rows/(cols==2048?1024:2048));
        ada89::validate(w,out,rows,cols,nullptr);
        ok(cudaMemcpy(got.data(),out,total*2,cudaMemcpyDeviceToHost));
        size_t wrong=0,zero=0;
        for(size_t i=0;i<got.size();i++) {
            if(got[i]==ref[i])continue;
            if(((got[i]|ref[i])&0x7fff)==0){++zero;continue;}
            if(wrong++<3)std::cerr<<"first failure "<<cols<<" "<<i<<" "<<got[i]<<"/"<<ref[i]<<std::endl;
        }
        std::cout<<cols<<" columns: "<<total<<" codes, "<<wrong<<" numeric errors, "
                 <<zero<<" signed-zero changes"<<std::endl;
        if(wrong||zero)return 2;
    }
    ok(cudaFree(out));ok(cudaFree(w));ada89::close();
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
