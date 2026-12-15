// CPU reference for the Windows split Q8_0-to-Q4 drafter & dynamic Q8_0 tail.
// Included by test_ple.cpp to share the checked mapped allocations.
#include "models/common/dflash2.h"
#include <cmath>
#include <climits>
#include <numeric>
namespace draft_test {
namespace df = seppia::dflash2;
int run(int hot) {
    constexpr int K=2048, B=64, P=256, M=8, T=16;
    const int R=P+hot;
    int chunks=df::q4_topk_blocks(P)+df::q4_hot_tail_blocks(hot);
    Mapped<int8_t> bytes(R*K);
    Mapped<__half> scales(R*B);
    Mapped<int32_t> map(R);
    Mapped<__nv_bfloat16> x(M*K);
    Mapped<int32_t> quant(M*K/4), ids(M*chunks*T);
    Mapped<float> xd(M*B), logits(M*chunks*T);
    Mapped<uint8_t> tiles(df::q4_lm_head_bytes(P,K));
    std::mt19937 random(1094);
    std::iota(map.host,map.host+R,0);
    std::shuffle(map.host+P,map.host+R,random);
    // Fix max(abs(q)) at 127 to exclude tie ambiguities, include signed and
    // zero weight scales. These are synthetic weights, never user model data.
    for(int i=0;i<R*B;++i) {
        for(int j=0;j<32;++j)bytes.host[i*32+j]=static_cast<int8_t>(int(random()%255)-127);
        bytes.host[i*32+i%32]=127;
        scales.host[i]=__float2half((static_cast<int>(random()%33)-16)/2048.f);
    }
    for(int i=0;i<M*K;++i){
        int v=i%32==0?127:static_cast<int>(random()%255)-127;
        x.host[i]=__float2bfloat16_rn(v/128.f);
    }
    seppia::weights::Dense w{};
    w.rows=R; w.cols=K; w.group_elems=32; w.data=bytes.device; w.scales=scales.device;
    w.format=seppia::weights::DenseFormat::q8_0; w.row_map=map.device;
    df::kernels::repack_q6k_to_q4_tiles(w,P,tiles.device,nullptr);
    check(cudaDeviceSynchronize());
    std::vector<double> ref(M*R);
    for(int i=0;i<M;++i)for(int r=0;r<R;++r){
        double sum=0.;
        for(int b=0;b<B;++b){
            const int offset=map.host[r]*B+b;
            const float s=__half2float(scales.host[offset]);
            const float d=r<P ? __half2float(__float2half(std::abs(s)*127.f*(1.f/7.f))) : s;
            int dot=0;
            for(int j=0;j<32;++j) {
                int q=bytes.host[offset*32+j];
                if (r<P)q=static_cast<int>(std::nearbyint(q*(s<0?-7.:7.)/127.));
                const int v=static_cast<int>(__bfloat162float(x.host[i*K+b*32+j])*128.f);
                dot+=q*v;
            }
            sum+=dot*static_cast<double>(d)/128.;
        }
        ref[i*R+r]=sum;
    }
    int mismatches=0, tested=0;
    double max_error=0.;
    for(int m=2;m<=M;++m) {
        df::kernels::q4_lm_head_topk(x.device,m,K,tiles.device,P,w,R,T,quant.device,
                                     xd.device,logits.device,ids.device,nullptr);
        check(cudaDeviceSynchronize());
        for(int i=0;i<m;++i) {
            std::vector<bool> seen(R);
            for(int j=i*chunks*T;j<(i+1)*chunks*T;++j){
                const int r=ids.host[j];
                const float actual=logits.host[j];
                if(r==INT_MAX && actual==-INFINITY) continue;
                if(r<0||r>=R||seen[r]||!std::isfinite(actual)){++mismatches;continue;}
                seen[r]=true;
                const double expected=ref[i*R+r];
                const double error=std::abs(expected-actual);
                max_error=std::max(error,max_error);
                if(error>5.e-5+1.e-6*std::abs(expected) && mismatches++<3)
                    std::printf("draft m=%d i=%d row=%d %.7f vs %.7f\n",m,i,r,actual,expected);
                ++tested;
            }
            mismatches+=static_cast<int>(std::count(seen.begin(),seen.end(),false));
        }
    }
    std::printf("Draft Q4/Q8 hot=%d: %d scores, max abs error %.9f, %d differences\n",
                hot,tested,max_error,mismatches);
    return mismatches;
}
}

