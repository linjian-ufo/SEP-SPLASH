// Optional CPU speaker isolation. The Rust host owns the verified ONNX
// runtime library and supplies two pinned VoxLock v2 graphs from memory.
// Audio never goes to a recognizer here. Only recurrent audio state crosses blocks.
#include "splash_export.h"
#include "../vendor/ort/onnxruntime_c_api.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
struct AudioStream {
    const OrtApi& api;
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtMemoryInfo* host = nullptr;
    OrtSession* enroll = nullptr;
    OrtSession* separate = nullptr;
    std::array<OrtValue*,3> reference{};
    std::array<OrtValue*,2> state{};
    std::vector<float> zeros;

    explicit AudioStream(const OrtApi& ap) : api(ap), zeros(6*32*256,0.f) {}
    AudioStream(const AudioStream&)=delete;
    AudioStream& operator=(const AudioStream&)=delete;
    void check(OrtStatus* status) {
        if (!status) return;
        api.ReleaseStatus(status);
        throw std::runtime_error("Speaker processing failed");
    }
    void init(const void* a,size_t na,const void* b,size_t nb) {
        check(api.CreateEnv(ORT_LOGGING_LEVEL_FATAL,"splash-audio",&env));
        check(api.DisableTelemetryEvents(env));
        check(api.CreateSessionOptions(&options));
        check(api.SetIntraOpNumThreads(options,2));
        check(api.SetInterOpNumThreads(options,1));
        check(api.AddSessionConfigEntry(options,"session.intra_op.allow_spinning","0"));
        check(api.AddSessionConfigEntry(options,"session.inter_op.allow_spinning","0"));
        check(api.CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&host));
        check(api.CreateSessionFromArray(env,a,na,options,&enroll));
        check(api.CreateSessionFromArray(env,b,nb,options,&separate));
        state[0]=input(zeros.data(),zeros.size(),{6,32,256});
        state[1]=input(zeros.data(),zeros.size(),{6,32,256});
    }
    ~AudioStream() {
        for(auto p:state) if(p) api.ReleaseValue(p);
        for(auto p:reference) if(p) api.ReleaseValue(p);
        if(enroll) api.ReleaseSession(enroll);
        if(separate) api.ReleaseSession(separate);
        if(host) api.ReleaseMemoryInfo(host);
        if(options) api.ReleaseSessionOptions(options);
        if(env) api.ReleaseEnv(env);
    }
    OrtValue* input(float* x, size_t n, std::initializer_list<int64_t> shape) {
        OrtValue* v=nullptr;
        check(api.CreateTensorWithDataAsOrtValue(host,x,n*sizeof(float),shape.begin(),shape.size(),
                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&v));
        return v;
    }
    void condition(float* ref) {
        if (!enroll || reference[0]) throw std::runtime_error("Reference already set");
        const char* name="enroll";
        const char* output[]={"enroll_n","k","v"};
        auto x=input(ref,48000,{1,48000});
        auto status=api.Run(enroll,nullptr,&name,&x,1,output,3,reference.data());
        api.ReleaseValue(x);
        check(status);
        api.ReleaseSession(enroll);
        enroll=nullptr;
    }
    void predict(float* pcm, size_t n, float* out, size_t frames) {
        if (!reference[0] || n!=384+128*frames || !frames || frames>128)
            throw std::runtime_error("Invalid frame input");
        const char* names[]={"wav","enroll_n","k","v","h","c"};
        const char* outputs[]={"frames","h_out","c_out"};
        auto x=input(pcm,n,{1,static_cast<int64_t>(n)});
        const OrtValue* inputs[]={x,reference[0],reference[1],reference[2],state[0],state[1]};
        std::array<OrtValue*,3> result{};
        auto status=api.Run(separate,nullptr,names,inputs,6,outputs,3,result.data());
        api.ReleaseValue(x);
        OrtTensorTypeAndShapeInfo* info=nullptr;
        try {
            check(status);
            check(api.GetTensorTypeAndShape(result[0],&info));
            size_t count=0;
            check(api.GetTensorShapeElementCount(info,&count));
            if(count!=frames*512) throw std::runtime_error("Unexpected output shape");
            void* data=nullptr;
            check(api.GetTensorMutableData(result[0],&data));
            std::copy_n(static_cast<const float*>(data),count,out);
        } catch(...) {
            if (info) api.ReleaseTensorTypeAndShapeInfo(info);
            for(auto p:result) if(p) api.ReleaseValue(p);
            throw;
        }
        api.ReleaseTensorTypeAndShapeInfo(info);
        api.ReleaseValue(result[0]);
        for(auto p:state) api.ReleaseValue(p);
        state={result[1],result[2]};
    }
};
}
SPLASH_EXPORT void* splash_focus_open(const OrtApiBase* base, const void* a, size_t na,
                                                        const void* b, size_t nb) noexcept {
    if(!base || !a || !b || !na || !nb) return nullptr;
    try {
        auto api=base->GetApi(ORT_API_VERSION);
        if(!api) return nullptr;
        auto focus=std::make_unique<AudioStream>(*api);
        focus->init(a,na,b,nb);
        return focus.release();
    } catch(...) { return nullptr; }
}
SPLASH_EXPORT int splash_focus_reference(void* p,float* ref,size_t samples) noexcept {
    if (!p || !ref || samples!=48000) return 0;
    try { static_cast<AudioStream*>(p)->condition(ref); return 1; }
    catch(...) { return 0; }
}
SPLASH_EXPORT int splash_focus_chunk(void* p,float* samples,size_t n,float* out,size_t frames) noexcept {
    if (!p || !samples || !out) return 0;
    try { static_cast<AudioStream*>(p)->predict(samples,n,out,frames); return 1; }
    catch(...) { return 0; }
}
SPLASH_EXPORT void splash_focus_close(void* p) noexcept {
    delete static_cast<AudioStream*>(p);
}
