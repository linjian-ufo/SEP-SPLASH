// Exercise Qwen4's public GDN prefill API in both modes. Compare every
// returned BF16, the next FP32 state, and the unused sentinel elements.
#include "native89.hpp"
#include "kernels/gdn/gdn.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace seppia;
using bf=__nv_bfloat16;
using namespace seppia::kernels::gdn;
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class T>struct Device {
    T* ptr{};size_t n;
    explicit Device(size_t count):n(count){check(cudaMalloc(&ptr,n*sizeof(T)));}
    ~Device(){cudaFree(ptr);}
    Device(const Device&)=delete;
    void fill(int tag,unsigned seed,bool zero){
        std::vector<T> x(n);
        for(size_t i=0;i<n;++i){
            seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
            float f=float(seed%8192)/8192;
            float val=tag==1?-.004f-f*.082f:tag==2?.05f+.9f*f:tag==3?.25f*(f-.5f):f-.5f;
            x[i]=T(zero?0.f:val);
        }
        check(cudaMemcpy(ptr,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const{
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(),ptr,x.size()*sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
};
struct Trial {
    Shape shape;
    int rows,stride,offset;
    Device<bf> x,y;
    Device<float> gain,beta,si,so;
    Device<unsigned char> scratch;
    cudaStream_t s{};
    Trial(Shape sh,int count,int pad,int extra,bool zeros):
        shape(sh),rows(count),stride(sh.qkv_dim()+pad),offset(extra),
        x(size_t(count)*stride+extra+8),y(size_t(count)*sh.value_dim()+16),
        gain(size_t(rows)*sh.v_heads),beta(gain.n),si(sh.recurrent_state_elems()+16),so(si.n),
        scratch(prefill_workspace_bytes(shape,rows)){
        check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        x.fill(0,0x896491u+rows,zeros);gain.fill(1,0x619abcu,false);
        beta.fill(2,0x628ad1u,false);si.fill(3,0x875432u,zeros);
    }
    ~Trial(){cudaStreamDestroy(s);}
    void launch(int init){
        const auto q=x.ptr+offset,k=q+shape.key_dim(),v=k+shape.key_dim();
        prefill(shape,q,k,v,stride,stride,stride,gain.ptr,beta.ptr,
                init==0?nullptr:(init==1?si.ptr:so.ptr),so.ptr,y.ptr,rows,s,scratch.ptr,scratch.n);
    }
    void run(bool active,int init,bool eligible){
        ada89::select(active?"auto":"decode");
        require(ada89::ready(),"SM89 required");
        check(cudaMemsetAsync(y.ptr,0x91,y.n*sizeof(bf),s));
        check(cudaMemsetAsync(so.ptr,0x83,so.n*sizeof(float),s));
        if(init==2)check(cudaMemcpyAsync(so.ptr,si.ptr,(si.n-16)*4,cudaMemcpyDeviceToDevice,s));
        launch(init);
        check(cudaStreamSynchronize(s));
        require(ada89::stats().recurrent_executions==(active && eligible?1u:0u),
                "Unexpected recurrent dispatch");
    }
    double time(bool use){
        run(use,1,true);
        cudaEvent_t a,b;
        check(cudaEventCreate(&a));check(cudaEventCreate(&b));
        std::vector<float> us;
        for(int i=0;i<15;++i){
            check(cudaEventRecord(a,s));
            for(int j=0;j<3;j++)launch(1);
            check(cudaEventRecord(b,s));check(cudaEventSynchronize(b));
            float ms;check(cudaEventElapsedTime(&ms,a,b));if(i>2)us.push_back(ms*1000/3);
        }
        check(cudaEventDestroy(a));check(cudaEventDestroy(b));
        std::sort(us.begin(),us.end());return us[us.size()/2];
    }
};
}
int main(int argc,char**)try{
    check(cudaSetDevice(0));check(cudaFree(nullptr));
    int cases=0;size_t out=0,state=0;
    for(int kind=0;kind<=6;++kind){
        Shape sh{};
        sh.head_map=(kind==3?HeadMap::grouped:HeadMap::tiled);
        if(kind==4)sh.k_heads=8;
        const std::vector<int> sizes=kind==0?std::vector<int>{128,160,256,512,1024,4096,8192,16384}:
              (kind==2?std::vector<int>{129,159,257,8191}:std::vector<int>{160,512});
        for(int n:sizes){
            Trial t(sh,n,kind==5?4:0,kind==6?4:0,kind==1);
            for(int i=0;i<3;i++){
                t.run(false,i,false);auto y=t.y.get();auto u=t.so.get();
                t.run(true,i,kind<2);auto z=t.y.get();auto v=t.so.get();
                require(!std::memcmp(y.data(),z.data(),y.size()*sizeof(bf)),"different GDN output");
                require(!std::memcmp(u.data(),v.data(),u.size()*sizeof(float)),"different recurrent state");
                cases++;out+=y.size();state+=u.size();
            }
            if(argc>1 && kind==0 && n>=4096){
                const double a=t.time(false),b=t.time(true),c=t.time(false);
                std::printf("%d tokens ref %.2f optimized %.2f ref %.2f ratio %.3f\n",n,a,b,c,(a+c)*.5/b);
            }
        }
    }
    std::printf("Passed %d GDN cases, %zu output and %zu state values including padding match bitwise\n",
                cases,out,state);
    ada89::close();
    return 0;
}catch(const std::exception& ex){std::fprintf(stderr,"%s\n",ex.what());return 1;}

