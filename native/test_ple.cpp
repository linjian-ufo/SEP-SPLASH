// Compare the fused CUDA gather to Seppia's CPU hash on every path of a small tree.
// Includes EOS, a negative image marker, the prompt boundary, and a non-full warp group.
#include "models/qwen4/kernels.h"
#include "models/qwen4/ple.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
namespace q = seppia::models::qwen4;
namespace k = q::kernels_q4;
using seppia::weights::Storage;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template <class T> struct Mapped {
    T* host = nullptr;
    T* device = nullptr;
    explicit Mapped(size_t elements) {
        check(cudaHostAlloc(&host,elements*sizeof(T),cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&device,host,0));
    }
    ~Mapped() { if (host) cudaFreeHost(host); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
};
static uint16_t cpu(const uint8_t* b, int lane, bool five) {
    __half scale;
    std::memcpy(&scale,b,2);
    float val=0;
    if(five) {
        uint32_t high;
        std::memcpy(&high,b+4,4);
        __half bias;
        std::memcpy(&bias,b+2,2);
        int q=(b[8+lane%16]>>(lane>=16?4:0))&15;
        if ((high>>lane)&1) q+=16;
        val=q*__half2float(scale)+__half2float(bias);
    } else {
        val=static_cast<int8_t>(b[2+lane])*__half2float(scale);
    }
    return std::bit_cast<uint16_t>(__float2bfloat16_rn(val));
}
static int run(bool five) {
    q::PleParams p{};
    k::PleDeviceParams d{};
    p.ngram_size=d.ngram_size=4;
    p.heads_per_ngram=d.heads_per_ngram=3;
    p.n_heads=d.n_heads=9;
    p.head_dim=d.head_dim=128;
    p.total_rows=d.total_rows=1031*p.n_heads;
    d.storage=five?Storage::q5_1:Storage::q8_0;
    d.eos_token_id=p.eos_token_id;
    d.fallback_token_id=p.image_token_id;
    for (int i=0;i<p.ngram_size;++i)
        p.multipliers[i]=d.multipliers[i]=UINT64_C(0x6174155b4381d7d3)+i*83;
    for(int h=0;h<p.n_heads;++h) {
        p.head_vocab_sizes[h]=d.head_vocab_sizes[h]=1031;
        p.head_offsets[h]=d.head_offsets[h]=1031*h;
    }
    std::mt19937 rand(147);
    const int block=five?24:34;
    Mapped<uint8_t> table(p.total_rows*4*block);
    for(size_t z=0;z<p.total_rows*4;++z) {
        uint8_t* b=table.host+z*block;
        for(int i=0;i<block;++i)b[i]=static_cast<uint8_t>(rand());
        const __half scale=__float2half((static_cast<int>(rand()%251)-128)*0.001731f);
        std::memcpy(b,&scale,2);
        if(five){
            const __half bias=__float2half((static_cast<int>(rand()%251)-128)*0.003151f);
            std::memcpy(b+2,&bias,2);
        }
    }
    Mapped<int32_t> tokens(8),prev(3);
    Mapped<int8_t> parent(8);
    Mapped<__nv_bfloat16> out(8*9*128);
    int tested=0,bad=0;
    for(int round=0;round<96;++round){
        const int n=round%8+1;
        const bool tree=(round/8)%2;
        for(int i=0;i<3;++i)prev.host[i]=rand()%240000;
        for(int i=0;i<n;++i) {
            tokens.host[i]=rand()%240000;
            parent.host[i]=i==0?-1:(tree?static_cast<int>(rand()%i):i-1);
        }
        if(round%3==0) tokens.host[round/3%n]=p.eos_token_id;
        if(round%4==0) tokens.host[round/4%n]=-7;
        if(round%5==0) prev.host[2]=p.eos_token_id;
        k::ple_uva_gather_dequant_iq4_nl(table.device,d,tokens.device,prev.device,
                                         tree?parent.device:nullptr,n,out.device,nullptr);
        check(cudaDeviceSynchronize());
        for(int i=0;i<n;++i) {
            std::vector<int32_t> path;
            for(int node=i;node>=0;node=parent.host[node]) path.push_back(tokens.host[node]);
            std::reverse(path.begin(),path.end());
            std::vector<int32_t> rows(path.size()*9);
            q::hash_tokens(p,path,std::span<const int32_t>(prev.host,3),rows);
            for(int h=0;h<9;++h){
                int r=rows[rows.size()-9+h];
                for(int col=0;col<128;++col) {
                    const auto want=cpu(table.host+(r*4+col/32)*block,col%32,five);
                    const auto got=std::bit_cast<uint16_t>(out.host[(i*9+h)*128+col]);
                    if (got!=want && bad++<3) std::printf("mismatch row=%d col=%d %04x != %04x\n",r,col,got,want);
                    ++tested;
                }
            }
        }
    }
    std::printf("PLE %s: %d bfloat16 values, %d differences\n",five?"Q5_1":"Q8_0",tested,bad);
    return bad;
}
#include "test_draft.h"
int main() {
    try { return (run(false)+run(true)+draft_test::run(512)+draft_test::run(7))!=0; }
    catch(const std::exception& e){ std::fprintf(stderr,"%s\n",e.what());return 2; }
}

