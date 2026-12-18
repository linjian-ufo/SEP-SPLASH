// In-process C ABI boundary. Only the Rust worker owns a model. No HTTP server in this library.
// Native tokenization, parsing and protocol codecs are from Seppia (see vendor/seppia/LICENSE).
#include "splash_export.h"
#include "seppia/engine.h"
#include "cli/sampling_defaults.h"
#include "core/log.h"
#include "models/common/dflash2.h"
#include "models/common/registry.h"
#include "models/qwen4/splash_policy.h"
#include "native89.hpp"
#include "round_time.hpp"
#include "models/common/splash_fit.h"
#include "serve/protocol.h"
#include "text/grammar.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <ctime>
#include <memory>
#include <string>
#include <string_view>

namespace {
using namespace seppia;
using namespace seppia::serve;
using models::qwen4::splash_policy;
using Send = int (*)(void*, int, const char*, size_t);
using Flag = std::atomic<bool>;
using Api = ApiProtocol;
struct Output final : SseSink {
    void* opaque;
    Send send;
    Flag* abort;
    bool started = false;
    Output(void* arg, Send cb, Flag* flag) : opaque(arg), send(cb), abort(flag) {}
    bool emit(int code, std::string_view s) {
        if (send(opaque, code, s.data(), s.size())) return true;
        if (abort) abort->store(true);
        return false;
    }
    void write(std::string_view s) override {
        started = true;
        emit(100, s);
    }
    void reply(const Json& j, int code = 200) { emit(code, dump(j)); }
    void error(Api api, int code, std::string_view what) noexcept {
        try {
            const auto j = protocol_error_body(api, code, what);
            if (started) {
                write(sse_frame(dump(j)));
                if (api == Api::chat_completions) write(sse_frame("[DONE]"));
            } else reply(j, code);
        } catch (...) { emit(500, R"({"error":{"message":"CUDA worker failure"}})"); }
    }
};
struct Runtime {
    std::string id;
    text::ChatFormat fmt;
    Sampling defaults;
    text::GrammarEngine grammar;
    ImageOptions vision;
    std::unique_ptr<Engine> engine;
    std::vector<int32_t> stops;
    std::optional<std::string> parser_stop;
    Runtime(const Options& o, const std::string& name) : id(name),
        fmt(models::load_chat_format(o.model_path)),
        defaults(cli::sampling::load(o.model_path).values), grammar(fmt),
        engine(open_engine(o)), stops(fmt.stop_ids()) {
        vision.enabled = engine->has_vision();
        vision.limits.tile_px = engine->vision_tile_px();
        if (o.overrides.ctx && engine->max_ctx_tokens() != o.overrides.ctx->tokens)
            throw std::runtime_error("CUDA allocated a smaller context than requested");
        if (o.vision_path && !vision.enabled) throw std::runtime_error("vision initialization failed");
        if (o.drafter.weights_path && engine->live_stats().drafter != o.overrides.drafter)
            throw std::runtime_error("DFlash2 initialization failed");
    }
    Json stats() const {
        auto j = stats_json(engine->live_stats(), {});
        // A parser stop also short-circuits the generation callback. Only
        // genuine disconnects/interruptions should read as "cancelled".
        if (parser_stop && j["last_request"]["finish"] == "cancelled")
            j["last_request"]["finish"] = *parser_stop;
        j["model"] = id;
        j["splash"] = {{"cuda",CUDART_VERSION},{"ple_mapped",splash_policy.mapped},
                       {"compact_rows",splash_policy.compact_rows},{"compact_passes",splash_policy.compact_passes},
                       {"tree_enabled",splash_policy.tree},{"tree_temperature",splash_policy.tree_temperature},
                       {"depth_decay",splash_policy.depth_decay},{"tree_width",splash_policy.width}};
        const auto& tt=seppia::ada89::timelog;
        const double denom=tt.warm?double(tt.warm):1.;
        j["splash"]["tree_timing"]={{"samples",tt.rounds},{"warm",tt.warm},
             {"wait_draft_us",tt.prep_us/denom},{"submit_us",tt.send_us/denom},
             {"wait_verify_us",tt.wait_us/denom},{"submit_total_us",tt.send_total_us},
             {"max_submit_us",tt.peak_us}};
        const auto a=seppia::ada89::stats();
        j["splash"]["machine"]={{"mode",a.mode},{"status",a.status},{"sha256",a.sha},
            {"sites",a.sites},{"up_layers",a.up_layers},{"down_layers",a.down_layers},
            {"up_exec",a.up_executions},{"down_exec",a.down_executions},
            {"shared_exec",a.shared_executions},{"aux_exec",a.auxiliary_executions},
            {"hc_exec",a.hc_executions},{"qsa_exec",a.qsa_executions},
            {"iq_exec",a.iq_executions},{"gate_exec",a.gate_executions},
            {"paired_exec",a.paired_executions},{"output_exec",a.output_executions},
            {"scan_exec",a.scan_executions},{"select_exec",a.select_executions},
            {"attention_exec",a.attention_executions},{"tree_exec",a.tree_executions},
            {"route_exec",a.route_executions},{"recurrent_exec",a.recurrent_executions},
            {"head_exec",a.head_executions},{"head_candidates",a.head_candidates},
            {"head_mib",a.head_mib},{"fold_exec",a.fold_executions}};
        return j;
    }
    void execute(std::string_view mode, const Json& body, Api api, Output& out,
                 std::span<const VideoPair> video, PromptAudio audio, std::span<const uint32_t> turns) {
        if (mode == "stats") { out.reply(stats()); return; }
        if (mode == "tokenize") {
            const std::string input = body.at(body.contains("content") ? "content" : "text").get<std::string>();
            auto tokens = fmt.tokenizer().encode(input,body.value("parse_special",true));
            out.reply({{"tokens", tokens},{"count",tokens.size()}}); return;
        }
        const int cap = engine->max_ctx_tokens();
        const bool count = mode == "count" || mode == "messages_count" || mode == "responses_count";
        const bool raw = mode == "text";
        Json translated;
        if (api == Api::anthropic_messages) translated = anthropic_to_chat_body(body,!count);
        if (api == Api::openai_responses) translated = responses_to_chat_body(body);
        if (raw) {
            translated=body;
            translated["messages"]=Json::array({{{"role","user"},{"content"," "}}});
        }
        auto media = vision;
        media.video = video;
        auto req=parse_request(translated.is_null()?body:translated,fmt,cap,defaults,media,
                               {.structured_outputs=true,.check_room=!count && mode!="template" && !raw});
        // Each span belongs to one trailing user turn. Empty spans preserve
        // alignment through silent windows. Only trusted FFI sizes are used.
        std::vector<PromptAudio> spans;
        if (!audio.bf16.empty()) {
            if (raw || audio.bf16.size() % PromptAudio::hidden || audio.rows() > PromptAudio::max_rows ||
                turns.size() > PromptAudio::max_spans)
                throw BadRequest("Invalid direct audio request", "messages");
            const auto prefix = fmt.tokenizer().encode("<|im_start|>user", true);
            const auto br = fmt.tokenizer().encode("\n", true);
            auto& ids = req.prompt_ids;
            const size_t count_turns = turns.empty() ? 1 : turns.size();
            if (prefix.empty() || br.size() != 1 || ids.size() + audio.rows() + count_turns >= static_cast<size_t>(cap))
                throw BadRequest("Direct audio exceeds the context limit", "messages");
            std::vector<size_t> pos(count_turns);
            auto last = ids.end();
            for (size_t i = count_turns; i > 0; --i) {
                auto it = std::find_end(ids.begin(), last, prefix.begin(), prefix.end());
                if (it == last)
                    throw BadRequest("Direct audio needs matching Qwen4 user messages", "messages");
                pos[i-1] = static_cast<size_t>(it - ids.begin()) + prefix.size();
                last = it;
            }
            size_t offset = 0, delta = 0;
            for (size_t i = 0; i < count_turns; ++i) {
                const int rows = turns.empty() ? audio.rows() : static_cast<int>(turns[i]);
                if (!rows) continue;
                if (rows < 0 || offset + rows > static_cast<size_t>(audio.rows()))
                    throw BadRequest("Invalid per-turn audio size", "messages");
                const auto start = static_cast<int>(pos[i] + delta);
                const auto values = audio.bf16.subspan(offset * PromptAudio::hidden, rows * PromptAudio::hidden);
                const auto bytes = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(values.data()), values.size_bytes());
                const auto identity = image::hash_pixels(PromptAudio::hidden, rows, bytes) ^
                                      uint64_t{0x415544494f563031};
                ids.insert(ids.begin() + start, rows + 1, br.front());
                for (int j = 0; j < rows; ++j) ids[start+1+j] = image::token_id(identity, j);
                for (auto& im : req.images) {
                    if (im.token_pos >= start) im.token_pos += rows + 1;
                }
                spans.push_back({start+1, values});
                offset += rows;
                delta += rows + 1;
            }
            if (offset != static_cast<size_t>(audio.rows()))
                throw BadRequest("Unassigned audio features", "messages");
            req.checkpoint_split = 0;
            req.max_new_tokens = std::min(req.max_new_tokens, cap - static_cast<int>(ids.size()));
        }
        if (mode=="template" || count) {
            Json detail={{"input_tokens",req.prompt_ids.size()}};
            size_t visual=0;
            for (const auto& im : req.images) {
                const auto n=image::tokens(im.height_px,im.width_px,media.limits.tile_px);
                if(im.video_pad_id) visual+=n;
                if(mode=="template") std::fill_n(req.prompt_ids.begin()+im.token_pos,n,
                    im.video_pad_id ? im.video_pad_id : fmt.image_placeholder_id());
            }
            if (!video.empty()) {
                detail["video_groups"]=video.size();
                detail["video_tokens"]=visual;
            }
            if (audio.rows()) {
                detail["audio_tokens"] = audio.rows();
                if (mode=="template") for (const auto& row : spans)
                    std::fill_n(req.prompt_ids.begin() + row.token_pos, row.rows(), 248076);
            }
            if(mode=="template") detail["prompt"]=fmt.decode(req.prompt_ids);
            out.reply(detail);
            return;
        }
        if (raw) {
            req.prompt_ids=fmt.tokenizer().encode(body.at("prompt").get<std::string>(),true);
            req.prefill_ids.clear();
            req.checkpoint_split=0;
            if (req.prompt_ids.empty() || req.prompt_ids.size()>=static_cast<size_t>(cap))
                throw BadRequest("empty or oversized prompt","prompt");
            req.max_new_tokens=std::min(req.max_new_tokens,cap-static_cast<int>(req.prompt_ids.size()));
        }
        if (req.response_format.is_constrained())
            req.sampling.constraint=grammar.create_constraint(req.response_format,req.prefill_ids);
        else if (req.tool_choice.is_constrained())
            req.sampling.constraint=grammar.create_tool_constraint(req.tool_choice,req.tools,
                req.parallel_tool_calls,req.enable_thinking,req.prefill_ids);
        if (req.enable_thinking && req.thinking_budget_tokens && *req.thinking_budget_tokens<req.max_new_tokens)
            req.sampling.constraint=grammar.wrap_thinking_budget(*req.thinking_budget_tokens,
                req.prefill_ids,std::move(req.sampling.constraint));
        text::StreamOptions opts;
        opts.stop=std::move(req.stop);
        opts.accumulate=!req.stream;
        opts.parallel_tool_calls=req.parallel_tool_calls;
        opts.tools=std::move(req.tools);
        auto parser=fmt.parser(req.prefill_ids,std::move(opts));
        const int input=static_cast<int>(req.prompt_ids.size());
        const std::string uid=body.at("_splash_id").get<std::string>();
        const auto created=static_cast<int64_t>(std::time(nullptr));
        std::unique_ptr<SseWriter> writer;
        if (req.stream) writer=make_sse_writer(api,out,uid,created,id,input,req.include_usage);
        std::vector<text::Delta> deltas;
        auto flush=[&]() {
            if (writer && !deltas.empty()) {
                for (const auto& d : text::merge_deltas(deltas)) writer->write_delta(d,parser.num_tokens());
            }
            deltas.clear();
        };
        auto on_tokens=[&](std::span<const int32_t> tokens) {
            if (out.abort->load(std::memory_order_relaxed)) return false;
            for (int32_t token:tokens) {
                if (parser.finished()) break;
                parser.feed(token,deltas);
            }
            flush();
            return !out.abort->load(std::memory_order_relaxed) && !parser.finished();
        };
        parser_stop.reset();
        const GenerateStats st=engine->generate(Prompt{req.prompt_ids,req.images,req.checkpoint_split,spans},
            req.max_new_tokens,req.sampling,stops,on_tokens,CancelToken{out.abort});
        if (out.abort->load()) return;
        const bool parser_completed = parser.finished();
        parser.finish(deltas); flush();
        if (parser_completed) parser_stop = parser.finish_reason();
        if (writer) writer->finish(parser.finish_reason(),parser.stop_sequence(),parser.num_tokens(),
                                    st.reused_tokens,parser.reasoning_tokens(),st);
        else out.reply(protocol_completion_json(api,uid,created,id,parser.result(),input,
                                               parser.num_tokens(),st.reused_tokens,st));
    }
};
}
static_assert(sizeof(seppia::SplashFit)==64 && sizeof(seppia::SplashRound)==216);
SPLASH_EXPORT int splash_abi() noexcept {return 7;}
SPLASH_EXPORT void splash_bind(void* context, seppia::SplashObserve observe, const seppia::SplashFit* fit) noexcept {
    seppia::splash_budget = {observe, context, *fit};
}
SPLASH_EXPORT Flag* splash_flag() noexcept {return new(std::nothrow) Flag(false);}
SPLASH_EXPORT void splash_abort(Flag* flag) noexcept {flag->store(true,std::memory_order_relaxed);}
SPLASH_EXPORT void splash_free_flag(Flag* flag) noexcept {delete flag;}
SPLASH_EXPORT void splash_close(Runtime* rt) noexcept {seppia::splash_budget={};delete rt;seppia::ada89::close();}
SPLASH_EXPORT Runtime* splash_open(const char* raw, size_t len, Send cb, void* arg) noexcept {
    Output out(arg,cb,nullptr);
    try {
        static const bool initialized=[](){log::init(log::Level::info);return true;}();
        (void)initialized;
        Json cfg=Json::parse(raw,raw+len);
        seppia::ada89::timelog={};
        seppia::ada89::select(cfg.value("machine","auto").c_str());
        if(!cfg.value("vocab_screen",false))seppia::ada89::disable_head();
        Options o;
        o.model_path=std::filesystem::u8path(cfg.at("model").get<std::string>());
        if (cfg.contains("vision") && !cfg["vision"].is_null()) {
            o.vision_path=std::filesystem::u8path(cfg["vision"].get<std::string>());
            o.overrides.has_vision=true;
        } else o.overrides.has_vision=false;
        if (cfg.contains("draft") && !cfg["draft"].is_null()) {
            o.drafter.weights_path=std::filesystem::u8path(cfg["draft"].get<std::string>());
            if (!dflash2::is_dflash2_checkpoint(*o.drafter.weights_path))
                throw std::runtime_error("invalid DFlash2 checkpoint");
            o.overrides.drafter=cfg.value("suffix",false)?draft::Kind::hybrid:draft::Kind::dflash2;
        } else o.overrides.drafter=draft::Kind::none;
        if (cfg.contains("lora") && cfg["lora"].is_string())
            o.loras.emplace_back(std::filesystem::u8path(cfg["lora"].get<std::string>()),1.0f);
        o.overrides.ctx=gpu::CtxLimit{gpu::CtxMode::fixed,cfg.at("context").get<int>()};
        o.overrides.is_embed_host=cfg.value("embed_host",true);
        o.overrides.kv=kv::Format::int8;
        const int chunk=cfg.value("chunk",0);
        if (chunk) o.overrides.prefill_chunk_tokens=chunk;
        o.vram_budget_bytes=cfg.value("budget",uint64_t{0});
        const int draft_len=cfg.value("draft_len",0);
        if (draft_len>0) {o.drafter.max_tokens=draft_len;o.drafter.max_tokens_explicit=true;}
        splash_policy={};
        splash_policy.mapped_ple=cfg.value("mapped",true);
        splash_policy.compact_draft=cfg.value("compact_draft",true);
        splash_policy.tree=cfg.value("tree",true);
        splash_policy.tree_temperature=cfg.value("tree_temp",1.25f);
        splash_policy.depth_decay=cfg.value("decay",0.95f);
        splash_policy.width=cfg.value("width",4);
        auto model=std::make_unique<Runtime>(o,cfg.at("id").get<std::string>());
        out.reply(model->stats());
        return model.release();
    } catch (const std::exception& e) {out.error(Api::chat_completions,500,e.what());}
      catch (...) {out.error(Api::chat_completions,500,"CUDA initialization failed");}
    return nullptr;
}
SPLASH_EXPORT void splash_run(Runtime* rt, const char* mode_c, const char* raw, size_t len,
                       Flag* flag, Send cb, void* arg, const seppia::serve::VideoPair* pairs,
                       size_t pair_count, const uint16_t* audio, size_t audio_rows, const uint32_t* turns, size_t turn_count) noexcept {
    Output out(arg,cb,flag);
    const std::string_view mode(mode_c);
    const Api api=(mode=="messages" || mode=="messages_count")?Api::anthropic_messages:
                  (mode=="responses" || mode=="responses_count")?Api::openai_responses:Api::chat_completions;
    try {
        if(pair_count>1024 || (pair_count && !pairs)) throw BadRequest("invalid video pair count","messages");
        if (audio_rows > PromptAudio::max_rows || (audio_rows && !audio) ||
            turn_count > PromptAudio::max_spans || (turn_count && (!turns || !audio_rows)))
            throw BadRequest("Invalid audio row count","messages");
        rt->execute(mode,Json::parse(raw,raw+len),api,out,{pairs,pair_count},
                    {0, {audio, audio_rows * PromptAudio::hidden}}, {turns, turn_count});
    } catch (const BadRequest& e) {out.error(api,e.status,e.what());}
      catch (const text::ChatError& e) {out.error(api,400,e.what());}
      catch (const text::GrammarError& e) {out.error(api,400,e.what());}
      catch (const Json::exception& e) {out.error(api,400,e.what());}
      catch (const std::invalid_argument& e) {out.error(api,400,e.what());}
      catch (const std::exception& e) {out.error(api,500,e.what());}
      catch (...) {out.error(api,500,"CUDA generation failed");}
}

