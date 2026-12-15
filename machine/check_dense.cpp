// Compare the 4090 D native dot product with the original CUDA S8TC path
// on identical data, including partial batches. Time rotating real-sized
// matrices to avoid reporting a cache-only result.
#include "native89.hpp"
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>
namespace seppia::kernels::dense::detail {
void s8tc_gemv_q8(const weights::Dense&,int,const int32_t*,const float2*,void*,float*,int,
                  bool,bool,Stream,float*,uint32_t*);
}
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
struct Fixture {
    const int rows,cols;
    const size_t stride=kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q8_0,rows,cols);
    const int copies=std::min(64,int(192*1024*1024/stride)+1);
    Buf<unsigned char> tile{stride*copies};
    Buf<int> q{size_t(cols*2)};
    Buf<float2> ds{size_t(cols/4)};
    Buf<uint16_t> a{size_t(rows*8)},b{size_t(rows*8)};
    weights::Dense w{};
    Fixture(int r,int k):rows(r),cols(k){
        require(stride==size_t(rows)*cols*34/32,"unexpected layout");
        w.rows=r;w.cols=k;w.format=weights::DenseFormat::q8_0;w.layout=weights::DenseLayout::s8tc_16x32;
        std::vector<unsigned char> base(stride);
        for(size_t i=0;i<stride;i+=544){
            for(int j=0;j<512;j+=4){unsigned z=rnd();std::memcpy(base.data()+i+j,&z,4);}
            for(int j=0;j<16;j++){
                uint16_t scale=uint16_t((rnd()&0x8000)|((rnd()%8192)+4096));
                std::memcpy(base.data()+i+512+2*j,&scale,2);
            }
        }
        for(int i=0;i<copies;i++)std::copy(base.begin(),base.end(),tile.h.begin()+stride*i);
        for(auto& v:q.h)v=int(rnd());
        for(auto& v:ds.h)v={float(int(rnd()%10000)-5000)*1.e-5f,0.f};
        tile.put();q.put();ds.put();
    }
    void run(bool hw,int m,int it) {
        w.data=tile.d+(it%copies)*stride;
        if(hw) {
            require(ada89::s8tc(w.data,q.d,ds.d,b.d,rows,cols,m,nullptr,true),"missing machine path");
        } else {
            kernels::dense::detail::s8tc_gemv_q8(w,m,q.d,ds.d,a.d,nullptr,114,false,true,nullptr,nullptr,nullptr);
        }
    }
    void test(int m) {
        ok(cudaMemset(a.d,0x77,a.h.size()*2));ok(cudaMemset(b.d,0x77,b.h.size()*2));
        run(false,m,0);run(true,m,0);
        a.read();b.read();
        int bad=0;
        for(size_t i=0;i<a.h.size();i++){
            if(a.h[i]==b.h[i])continue;
            if(bad++<2) std::fprintf(stderr,"%d x %d m%d [%zu] ref=%04x got=%04x\n",rows,cols,m,i,a.h[i],b.h[i]);
        }
        require(!bad,"S8TC result mismatch");
    }
    float median(bool hw,int m){
        cudaEvent_t start{},end{};
        ok(cudaEventCreate(&start));ok(cudaEventCreate(&end));
        std::vector<float> us;
        for(int j=0;j<16;j++)run(hw,m,j);
        constexpr int reps=768;
        for(int s=0;s<5;s++){
            ok(cudaEventRecord(start));
            for(int j=0;j<reps;j++)run(hw,m,j);
            ok(cudaEventRecord(end));ok(cudaEventSynchronize(end));float ms;
            ok(cudaEventElapsedTime(&ms,start,end));us.push_back(ms*1000/reps);
        }
        ok(cudaEventDestroy(start));ok(cudaEventDestroy(end));
        std::sort(us.begin(),us.end());return us[2];
    }
};
}
int main(int argc,char** argv)try {
    ok(cudaSetDevice(0));ok(cudaFree(nullptr));
    ada89::select("packed"); // block automatic dispatch for the reference
    require(ada89::ready(),"SM89 required");
    const bool bench=argc>1 && std::string(argv[1])=="bench";
    std::printf("SM89 SHA %s\n",ada89::stats().sha);
    std::puts("rows,cols,m,reference_us,native_us,ratio");
    int cases=0;size_t inspected=0;
    for(auto [r,k]:std::vector<std::pair<int,int>>{{12288,2048},{9216,2048},{8192,2048},
                      {2048,4096},{2048,2048},{2048,1024},{2048,512}}){
        Fixture f(r,k);
        for(int m=2;m<=8;m++){
            auto p=ada89::stats().shared_executions;
            f.test(m);cases++;inspected+=size_t(r)*m;
            require(ada89::stats().shared_executions==p+1,"invalid dispatch");
        }
        if(bench)for(int m:{8,4}){
            float a=f.median(false,m),b=f.median(true,m);
            std::printf("%d,%d,%d,%.3f,%.3f,%.4f\n",r,k,m,a,b,a/b);
        }
        std::fflush(stdout);
    }
    std::printf("Passed %d GEMV cases, %zu results match bitwise\n",cases,inspected);
    ada89::close();return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
