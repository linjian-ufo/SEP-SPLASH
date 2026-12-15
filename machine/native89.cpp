#include "native89.hpp"
#include "bounds.hpp"
#include <cstddef>
#include "e4m3.hpp"
#include "hc.hpp"
#include "route.hpp"
#include "qsa.hpp"
#include "attention.hpp"
#include "prompt_plan.hpp"
#include "prefill.hpp"
#include <cuda.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace seppia::ada89 {
using namespace kernels;
namespace {
#include "ada89_blob.inc"
struct Bindings {
    std::string mode="auto";
    const char* status="not_loaded";
    CUmodule handle{};
    CUcontext owner{};
    CUfunction pack_up{},pack_down{},validate{},up{},down{},tree{};
    CUfunction dense[4]{},prompt[4]{},hc_down{},qs{},qt{},iq{},swiglu{};
    CUfunction pairs{},fp8_gate{},fp8_out{},scan{},attend{},route[3]{};
    CUdeviceptr counters{},vocab{};
    CUfunction fold{},vocab_pack{},vocab_begin{},vocab_upper{},vocab_seed{},vocab_compact{},vocab_finish{};
    const void *head_data{},*head_scales{};
    bool tried_head{};
    unsigned up_layers{},down_layers{},up_grid{},down_grid{};
    bool tried{};
};
thread_local Bindings rt;
void check(CUresult r,const char* where) {
    if(r==CUDA_SUCCESS)return;
    const char* msg=nullptr;
    cuGetErrorString(r,&msg);
    throw std::runtime_error(std::string("Ada89 ")+where+": "+(msg?msg:"CUDA driver error"));
}
template<class... A>
void launch(CUfunction f,unsigned x,unsigned y,unsigned block,cudaStream_t stream,A... args) {
    if(!f||!rt.handle)throw std::runtime_error("Ada89 module unavailable");
    void* params[]={static_cast<void*>(&args)...};
    check(cuLaunchKernel(f,x,y,1,block,1,1,0,stream,params,nullptr),"launch");
}
unsigned gy(unsigned override_grid,int m) {
    if(override_grid)return std::min(override_grid,unsigned(m*8));
    return std::max(8,2*m);
}
} // namespace

void close() noexcept {
    if(rt.vocab)cuMemFree(rt.vocab);
    if(rt.handle)cuModuleUnload(rt.handle);
    rt=Bindings{};
}
void select(const char* mode) {
    close();
    rt.mode=mode;
    if(rt.mode!="auto" && rt.mode!="off" && rt.mode!="up" && rt.mode!="down" && rt.mode!="packed" &&
       rt.mode!="dense" && rt.mode!="experts" && rt.mode!="prefill" && rt.mode!="decode" && rt.mode!="qsa")
        throw std::invalid_argument("invalid Ada89 mode");
}
bool prompt_plan() noexcept {
    return rt.handle && (rt.mode=="auto" || rt.mode=="prefill");
}
void grid(unsigned u,unsigned d){rt.up_grid=u;rt.down_grid=d;}
bool ready() {
    if(rt.tried)return rt.handle!=nullptr;
    rt.tried=true;
    if(rt.mode=="off"){rt.status="disabled";return false;}
    CUdevice dev{};
    check(cuCtxGetCurrent(&rt.owner),"current context");
    if(!rt.owner){rt.status="no_context";return false;}
    check(cuCtxGetDevice(&dev),"device");
    int major{},minor{};
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"SM major");
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"SM minor");
    if(major!=8||minor!=9){rt.status="incompatible_sm";return false;}
    CUmodule candidate{};
    if(cuModuleLoadData(&candidate,kImage)!=CUDA_SUCCESS){rt.status="module_unavailable";return false;}
    auto bind=[&](CUfunction& f,const char* name) {
        check(cuModuleGetFunction(&f,candidate,name),name);
        int version{};
        check(cuFuncGetAttribute(&version,CU_FUNC_ATTRIBUTE_BINARY_VERSION,f),name);
        if(version!=89)throw std::runtime_error("Unexpected machine image");
    };
    try {
        bind(rt.pack_up,"ada89_pack_up");bind(rt.pack_down,"ada89_pack_down");
        bind(rt.validate,"ada89_validate");bind(rt.up,"ada89_moe_up");
        bind(rt.down,"ada89_moe_down");bind(rt.tree,"ada89_moe_down_tree");
        bind(rt.dense[0],"ada89_s8tc_512");
        bind(rt.dense[1],"ada89_s8tc_1024");
        bind(rt.dense[2],"ada89_s8tc_2048");
        bind(rt.dense[3],"ada89_s8tc_4096");
        bind(rt.hc_down,"ada89_hc_reduce");
        bind(rt.qs,"ada89_qsa_small");bind(rt.qt,"ada89_qsa_tensor");
        bind(rt.scan,"ada89_qsa_scan");
        bind(rt.attend,"ada89_attn_fp8");
        bind(rt.route[0],"ada89_route_4");
        bind(rt.route[1],"ada89_route_6");
        bind(rt.route[2],"ada89_route_8");
        bind(rt.fold,"ada89_scale_mix");
        bind(rt.vocab_pack,"ada89_vocab_pack");bind(rt.vocab_begin,"ada89_vocab_begin");
        bind(rt.vocab_upper,"ada89_vocab_upper");bind(rt.vocab_compact,"ada89_vocab_compact");
        bind(rt.vocab_seed,"ada89_vocab_seed");bind(rt.vocab_finish,"ada89_vocab_finish");
        bind(rt.prompt[0],"ada89_prefill_up_32");
        bind(rt.prompt[1],"ada89_prefill_up_128");
        bind(rt.prompt[2],"ada89_prefill_down_32");
        bind(rt.prompt[3],"ada89_prefill_down_128");
        bind(rt.iq,"ada89_iq4_up");bind(rt.swiglu,"ada89_shared_gate");
        bind(rt.pairs,"ada89_e4m3_test");
        bind(rt.fp8_gate,"ada89_e4m3_gate");
        bind(rt.fp8_out,"ada89_e4m3_output");
        size_t bytes{};
        check(cuModuleGetGlobal(&rt.counters,&bytes,candidate,"ada89_counts"),"execution counters");
        if(bytes!=17*sizeof(unsigned))throw std::runtime_error("invalid native counter layout");
        check(cuMemsetD32(rt.counters,0,17),"reset counters");
        // Publish the module only when reset is visible to nonblocking
        // graph and inference streams. This runs once per model load.
        check(cuStreamSynchronize(nullptr),"initialize counters");
        rt.handle=candidate;
        rt.status="loaded";
    }catch(...){
        cuModuleUnload(candidate);
        throw;
    }
    return true;
}
Status stats() {
    sm89_screen::U64 head_stats[2]{};
    using sm89_screen::Storage;
    static_assert(offsetof(Storage,kept)==offsetof(Storage,calls)+8);
    if(rt.vocab)check(cuMemcpyDtoH(head_stats,rt.vocab+offsetof(Storage,calls),sizeof(head_stats)),"vocabulary counters");
    unsigned c[17]={};
    if(rt.handle)check(cuMemcpyDtoH(c,rt.counters,sizeof(c)),"read counters");
    return {rt.mode.c_str(),rt.status,kImageSHA256,kAssembledSites,rt.up_layers,rt.down_layers,c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7],c[8],c[9],c[10],c[11],c[12],c[13],c[14],c[15],
        head_stats[0],head_stats[1],rt.vocab?unsigned((sizeof(Storage)+1048575u)>>20):0u,c[16]};
}
void disable_head() noexcept {rt.tried_head=true;}
void allow_head(const void* data,const void* scales) {
    if(!rt.handle || rt.tried_head || (rt.mode!="auto" && rt.mode!="decode"))return;
    rt.head_data=data;
    rt.head_scales=scales;
}
bool cache_head(const void* data,const void* scales,cudaStream_t stream) {
    using namespace sm89_screen;
    if(!rt.handle || !data || !scales || data!=rt.head_data || scales!=rt.head_scales)return false;
    if(rt.tried_head)return rt.vocab!=0;
    rt.tried_head=true;
    // Before graph capture, reserve an optional working copy on this GPU.
    // Any lack of space leaves the ordinary Q8_0 path and its graph intact.
    size_t free=0,total=0;
    check(cuMemGetInfo(&free,&total),"vocabulary memory");
    if(free<sizeof(Storage)+(size_t(3)<<30))return false;
    CUdeviceptr dev{};
    const auto result=cuMemAlloc(&dev,sizeof(Storage));
    if(result==CUDA_ERROR_OUT_OF_MEMORY)return false;
    check(result,"vocabulary storage");
    try {
        check(cuMemsetD32Async(dev+offsetof(Storage,sketch)+offsetof(Sketch,corrupt),0,1,stream),"init sketch");
        check(cuMemsetD32Async(dev+offsetof(Storage,calls),0,4,stream),"init vocabulary statistics");
        launch(rt.vocab_pack,G,1,256,stream,data,scales,dev+offsetof(Storage,sketch));
        rt.vocab=dev;
    } catch(...) {cuMemFree(dev);throw;}
    return true;
}
void head(const int* q,const float2* ds,float* out,int m,cudaStream_t stream,bool bounds_only) {
    using namespace sm89_screen;
    if(!rt.vocab || !q || !ds || !out || (m!=4 && m!=6 && m!=8))
        throw std::invalid_argument("invalid SM89 greedy head");
    const auto sketch=rt.vocab+offsetof(Storage,sketch);
    const auto work=rt.vocab+offsetof(Storage,work);
    launch(rt.vocab_begin,1,1,256,stream,q,ds,m,work);
    launch(rt.vocab_upper,G,1,128,stream,sketch,q,ds,work,out,m);
    if(bounds_only)return;
    launch(rt.vocab_seed,m*2,1,128,stream,rt.head_data,rt.head_scales,q,ds,rt.vocab,out,m);
    launch(rt.vocab_compact,V/256,1,256,stream,sketch,work,out,m);
    launch(rt.vocab_finish,G,1,128,stream,rt.head_data,rt.head_scales,q,ds,rt.vocab,out,m);
}
// Scale metadata is normally absent in GGUF Q8_0. The first row's scale
// address identifies the packed layout. Raw GPU and host rows stay distinct.
void pack(Expert& e,cudaStream_t stream,int count) {
    if(count<1 || count>256)throw std::invalid_argument("invalid expert count");
    if(!ready()||rt.mode=="dense"||rt.mode=="qsa")return;
    if(e.w13 && e.w13_format==ExpertFormat::q8_0 && !e.w13_scale && !e.w13_factor &&
       e.gate_up==GateUpLayout::split && rt.mode!="down") {
        launch(rt.pack_up,1024*count,1,256,stream,const_cast<void*>(e.w13));
        e.w13_scale=static_cast<const uint8_t*>(e.w13)+2048;
        ++rt.up_layers;
    }
    if(e.w2 && e.w2_format==ExpertFormat::q8_0 && !e.w2_scale && !e.w2_factor && rt.mode!="up") {
        launch(rt.pack_down,2048*count,1,128,stream,const_cast<void*>(e.w2));
        e.w2_scale=static_cast<const uint8_t*>(e.w2)+512;
        ++rt.down_layers;
    }
}
void validate(const void* packed,void* out,int rows,int cols,cudaStream_t stream) {
    if((cols!=2048&&cols!=512)||rows<=0||rows%8)throw std::invalid_argument("invalid check dimensions");
    launch(rt.validate,rows*(cols/32)/128,1,128,stream,packed,out,cols);
}
bool up(const uint16_t* x,int m,const int32_t* idx,const Expert& e,uint16_t* out,cudaStream_t stream) {
    if(rt.handle && (rt.mode=="auto" || rt.mode=="experts" || rt.mode=="up" || rt.mode=="decode") &&
       e.w13 && e.w13_format==ExpertFormat::iq4_xs && !e.w13_scale && !e.w13_factor &&
       e.gate_up==GateUpLayout::split && m>=2 && m<=8) {
        launch(rt.iq,228,1,18*32,stream,x,idx,e.w13,m,out);
        return true;
    }
    if(!rt.handle || rt.mode=="packed" || rt.mode=="prefill" || e.w13_format!=ExpertFormat::q8_0 ||
       e.w13_scale!=static_cast<const uint8_t*>(e.w13)+2048 || e.gate_up!=GateUpLayout::split)return false;
    const unsigned rows=rt.up_grid==0 && m>=7 ? 28u : gy(rt.up_grid,m);
    launch(rt.up,64,rows,512,stream,x,idx,e.w13,m,out);
    return true;
}
bool down(const uint16_t* x,int m,const int32_t* idx,const float* weights,
          const Expert& e,const float* conv,float* state,float* out,float* hist,
          uint16_t* scratch,uint32_t* counters,const uint8_t* tree,cudaStream_t stream) {
    if(!rt.handle || rt.mode=="packed" || rt.mode=="prefill" || e.w2_format!=ExpertFormat::q8_0 ||
       e.w2_scale!=static_cast<const uint8_t*>(e.w2)+512)return false;
    launch(tree?rt.tree:rt.down,128,gy(rt.down_grid,m),128,stream,x,idx,weights,e.w2,m,conv,state,out,hist,
           scratch,counters,tree);
    return true;
}
bool prefill(bool up,const Expert& e,const uint16_t* x,uint16_t* out,int tokens,
             const moe::RouteWork& work,cudaStream_t stream) {
    if(!rt.handle || (rt.mode!="auto" && rt.mode!="experts" && rt.mode!="prefill"))return false;
    if(!work.shape.matches(2048,512,256) || work.shape.softcap_act || tokens<=0 ||
       !work.tiles || !work.tiles_n || !x || !out)return false;
    const int m=work.tile_rows>0?work.tile_rows:moe::tile_rows(tokens);
    if(m!=32 && m!=128)return false;
    const auto* map=up?work.pair_token:work.pair_dst;
    const auto* weights=static_cast<const uint8_t*>(up?e.w13:e.w2);
    if(!map || !weights || (up && e.gate_up!=GateUpLayout::split) ||
       (up?e.w13_format:e.w2_format)!=ExpertFormat::q8_0 ||
       (up?e.w13_scale:e.w2_scale)!=weights+(up?2048:512))return false;
    const auto cap=(size_t(tokens)*8+m-1)/m+256;
    if(cap>65535 || (work.max_tiles>0 && cap>size_t(work.max_tiles)))return false;
    launch(rt.prompt[(up?0:2)+(m==128?1:0)],up?8:16,unsigned(cap),256,stream,
           weights,x,out,work.tiles_n,work.tiles,map);
    return true;
}
namespace {
bool e4_valid(const weights::Dense& w,int rows,int cols) {
    return w.layout==weights::DenseLayout::row_major && w.format==weights::DenseFormat::fp8 &&
           w.data && w.scales && !w.row_map && !w.strip_map && !w.zeros &&
           w.rows==rows && w.cols==cols && !(reinterpret_cast<uintptr_t>(w.data)&15);
}
bool e4_enabled(const void* x,void* y,int m,bool force) {
    return rt.handle && (force || rt.mode=="auto" || rt.mode=="dense") && m>=2 && m<=8 &&
           x && y && !(reinterpret_cast<uintptr_t>(x)&15);
}
}
void fp8_test(uint32_t* out,cudaStream_t stream) {
    if(!out)throw std::invalid_argument("null diagnostic output");
    launch(rt.pairs,256,1,256,stream,out);
}
bool fp8_gate(const weights::Dense& a,const weights::Dense& b,const void* x,void* y,int m,
              cudaStream_t stream,bool force_test) {
    if(!e4_enabled(x,y,m,force_test)||!e4_valid(a,512,2048)||!e4_valid(b,512,2048))return false;
    launch(rt.fp8_gate,64,1,128,stream,a.data,b.data,a.scales,b.scales,x,y,m);
    return true;
}
bool fp8_output(const weights::Dense& w,const void* x,void* y,int m,cudaStream_t stream,bool force_test) {
    if(!e4_enabled(x,y,m,force_test)||!e4_valid(w,2048,4096))return false;
    launch(rt.fp8_out,128,1,512,stream,w.data,w.scales,x,m,y);
    return true;
}

bool gate(const void* wg,const void* wu,const int32_t* q,const float2* ds,
          float* scratch,uint32_t* sync,uint16_t* out,int32_t* qo,float2* dso,
          int m,cudaStream_t stream,bool force_test) {
    if(!rt.handle || (!force_test && rt.mode!="auto" && rt.mode!="dense") ||
       !wg || !wu || !q || !ds || !scratch || !sync || m<2 || m>8)return false;
    launch(rt.swiglu,16,7,256,stream,wg,wu,q,ds,scratch,sync,out,qo,dso,m);
    return true;
}
bool s8tc(const void* tile,const int32_t* qs,const float2* ds,uint16_t* out,
          int rows,int cols,int m,cudaStream_t stream,bool force_test) {
    if(!rt.handle || (!force_test && rt.mode!="auto" && rt.mode!="dense") || !tile || !qs || !ds || !out ||
       rows<16 || rows%16 || m<1 || m>8)return false;
    if(!force_test && (rows<2048 || m<2))return false;
    const int k=cols==512?0:cols==1024?1:cols==2048?2:cols==4096?3:-1;
    if(k<0)return false;
    launch(rt.dense[k],rows/16,1,128,stream,tile,qs,ds,out,rows,m);
    return true;
}
bool hc_reduce(const void* tile,const int32_t* q,const float2* ds,float* partial,unsigned* sync,
               uint16_t* out,float* tail,int32_t* qo,float2* dso,int rows,int m,cudaStream_t stream,bool force) {
    if(!rt.handle || (!force && rt.mode!="auto" && rt.mode!="dense") ||
       !tile || !q || !ds || !partial || !sync || !qo || !dso ||
       rows<260 || rows>272 || m<2 || m>8)return false;
    launch(rt.hc_down,9,8,256,stream,tile,q,ds,partial,sync,out,tail,qo,dso,m);
    return true;
}
bool attention(const kernels::attn::GqaPrefill& a,int dense,int hs,int rs,
               float scale_log2e,cudaStream_t stream) {
    if(!prompt_plan() || a.format!=kv::Format::fp8 || a.pos_dev || a.pos0<0 || a.pos0>524288 ||
       a.tokens<=dense || dense<0 || a.tokens>524288-a.pos0 || a.pos0+dense<2048 ||
       a.shape.q_heads!=16 || a.shape.kv_heads!=2 || a.shape.head_dim!=256 ||
       a.compress_ratio!=4 || a.top_blocks!=512 || a.budget_tokens!=2048 ||
       !a.selected_blocks || !a.k_cache || !a.v_cache || !a.q || !a.out ||
       (a.gate && ((hs|rs)&7)) ||
       ((reinterpret_cast<uintptr_t>(a.q)|reinterpret_cast<uintptr_t>(a.gate)|
         reinterpret_cast<uintptr_t>(a.k_cache)|reinterpret_cast<uintptr_t>(a.v_cache)|
         reinterpret_cast<uintptr_t>(a.out)|reinterpret_cast<uintptr_t>(a.selected_blocks))&15))return false;
    launch(rt.attend,a.tokens-dense,2,128,stream,
           a.q,a.gate,hs,rs,a.k_cache,a.v_cache,dense,a.pos0,a.selected_blocks,scale_log2e,a.out);
    return true;
}
bool route(const kernels::dense::Router& a,cudaStream_t stream,bool force_test){
    if(!rt.handle || (!force_test && rt.mode!="auto" && rt.mode!="dense") ||
       (a.m!=4 && a.m!=6 && a.m!=8) || !a.use_softmax || a.bias ||
       a.hidden!=2048 || a.experts!=256 || a.top_k!=8 || !a.x_bf16 || !a.w_bf16 ||
       !a.idx || !a.wts || !a.workspace.scratch || !a.workspace.counters ||
       a.workspace.counter_bytes<sizeof(unsigned) || a.workspace.scratch_bytes<size_t(a.m)*256*4 ||
       bool(a.extra_row_w_bf16)!=bool(a.extra_row_out_bf16) ||
       ((uintptr_t(a.x_bf16)|uintptr_t(a.w_bf16)|uintptr_t(a.extra_row_w_bf16))&15))return false;
    launch(rt.route[(a.m-4)/2],a.extra_row_w_bf16?65u:64u,1,256,stream,a.x_bf16,a.w_bf16,
           a.extra_row_w_bf16,a.extra_row_out_bf16,a.workspace.scratch,a.workspace.counters,a.idx,a.wts);
    return true;
}
bool fold(const void* x,const void* gate,const float* rows,const float* columns,void* out,
          void* taps,int n,int stride,int slot,cudaStream_t stream) {
    if(!prompt_plan() || n<128 || n>524288 || !x || !gate || !rows || !columns || !out ||
       ((uintptr_t(x)|uintptr_t(gate)|uintptr_t(out)|uintptr_t(taps))&15) ||
       (uintptr_t(columns)&7) || (uintptr_t(rows)&3) ||
       (taps && (slot<0 || slot>=stride)))return false;
    launch(rt.fold,unsigned(n),1,256,stream,x,gate,rows,columns,out,taps,stride,slot);
    return true;
}
unsigned* recurrent_count() noexcept {
    return prompt_plan()?reinterpret_cast<unsigned*>(rt.counters)+15:nullptr;
}
unsigned* tree_count() noexcept {
    return rt.handle?reinterpret_cast<unsigned*>(rt.counters)+13:nullptr;
}
unsigned* selector_count() noexcept {
    return rt.handle?reinterpret_cast<unsigned*>(rt.counters)+11:nullptr;
}
bool score(const kernels::attn::QsaIndexSelect& a,int blocks,float* scores,
           uint32_t* done,cudaStream_t stream,bool force_test) {
    if((force_test || prompt_plan() || rt.mode=="qsa") && rt.handle && !a.tree_mode &&
       !a.pos_dev && !done && a.q_heads==4 && a.head_dim==128 && a.compress_ratio==4 &&
       a.m>=32 && a.m<=1024 && blocks>=512 && blocks<=131072 && a.pos0>=0 && a.pos0<=524288 &&
       scores && a.q_idx && a.k_pool_fp8 &&
       ((reinterpret_cast<uintptr_t>(a.q_idx)|reinterpret_cast<uintptr_t>(a.k_pool_fp8))&15)==0){
        launch(rt.scan,(blocks+63)/64,(a.m+31)/32,128,stream,
               a.q_idx,a.k_pool_fp8,a.m,int(a.pos0),blocks,scores);
        return true;
    }
    if(!rt.handle || (!force_test && rt.mode!="auto" && rt.mode!="qsa") || !a.tree_mode ||
       !a.pos_dev || a.q_heads!=4 || a.head_dim!=128 || a.compress_ratio!=4 ||
       blocks<=0 || blocks>262144 || !scores || !a.q_idx || !a.k_pool_fp8 || a.m<2 || a.m>8)return false;
    // Shape based on the device's captured capacity. The live prefix length
    // is read on the GPU so graphs remain reusable across decode positions.
    if(a.m<7)
        launch(rt.qs,a.m,std::min(228,(blocks+31)/32),128,stream,
               a.q_idx,a.k_pool_fp8,a.m,a.pos_dev,blocks,scores,done);
    else
        launch(rt.qt,std::min(228,(blocks+31)/32),1,128,stream,
               a.q_idx,a.k_pool_fp8,a.m,a.pos_dev,blocks,scores,done);
    return true;
}
} // namespace seppia::ada89
