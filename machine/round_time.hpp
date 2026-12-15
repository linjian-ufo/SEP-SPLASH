#pragma once
#include <chrono>
#include <cstdint>
namespace seppia::ada89 {
// CPU phase durations, NOT kernel times. All samples on the single worker.
// Include a separate steady-state sum to exclude first graph instantiation.
struct Timing {
    using Clock=std::chrono::steady_clock;
    using TP=Clock::time_point;
    uint64_t rounds{},warm{};
    double prep_us{},send_us{},wait_us{},send_total_us{},peak_us{};
    static double us(TP a,TP b) {return std::chrono::duration<double,std::micro>(b-a).count();}
    void observe(TP start,TP ready,TP sent,TP done) {
        const auto submit=us(ready,sent);
        send_total_us+=submit;
        if(submit>peak_us)peak_us=submit;
        if(++rounds<=3 || submit>=2500.)return;
        ++warm;
        prep_us+=us(start,ready);send_us+=submit;wait_us+=us(sent,done);
    }
};
inline thread_local Timing timelog{};
}
