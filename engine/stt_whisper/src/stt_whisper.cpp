#include "stt_whisper.h"
#include "whisper.h"
#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <thread>

namespace {

struct WhisperHandle {
    whisper_context* ctx = nullptr;
    int threads = 4;
};

void silent_log(ggml_log_level, const char*, void*) {}

std::string strip_non_speech_tags(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    bool in_bracket = false;
    bool in_paren = false;

    for (size_t i = 0; i < input.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(input[i]);
        if (c == '[') { in_bracket = true; continue; }
        if (c == ']' && in_bracket) { in_bracket = false; continue; }
        if (c == '(') { in_paren = true; continue; }
        if (c == ')' && in_paren) { in_paren = false; continue; }
        if (in_bracket || in_paren) continue;

        // Omitir simbolo musical UTF-8 '♪' (E2 99 AA) o '♫' (E2 99 AB)
        if (i + 2 < input.size() &&
            static_cast<unsigned char>(input[i]) == 0xE2 &&
            static_cast<unsigned char>(input[i + 1]) == 0x99 &&
            (static_cast<unsigned char>(input[i + 2]) == 0xAA ||
             static_cast<unsigned char>(input[i + 2]) == 0xAB)) {
            i += 2;
            continue;
        }
        out.push_back(static_cast<char>(c));
    }

    // Colapsar espacios y recortar inicio/fin
    std::string clean;
    clean.reserve(out.size());
    bool prev_ws = true;
    for (unsigned char c : out) {
        if (std::isspace(c)) {
            if (!prev_ws) {
                clean.push_back(' ');
                prev_ws = true;
            }
        } else {
            clean.push_back(static_cast<char>(c));
            prev_ws = false;
        }
    }
    while (!clean.empty() && clean.back() == ' ') clean.pop_back();
    return clean;
}

} // namespace

extern "C" {

stt_whisper_handle stt_whisper_create() {
    return new WhisperHandle();
}

int stt_whisper_init(stt_whisper_handle h, const char* model_path, int n_threads) {
    if (!h || !model_path || !*model_path) return -1;
    WhisperHandle* wh = static_cast<WhisperHandle*>(h);
    if (wh->ctx) {
        whisper_free(wh->ctx);
        wh->ctx = nullptr;
    }

    whisper_log_set(silent_log, nullptr);
    ggml_log_set(silent_log, nullptr);

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = false;

    wh->ctx = whisper_init_from_file_with_params(model_path, cparams);
    if (!wh->ctx) return -1;

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    wh->threads = (n_threads > 0) ? n_threads : std::min(8, hw);
    return 0;
}

int stt_whisper_transcribe(
    stt_whisper_handle h,
    const float* pcm_16k,
    int n_samples,
    const char* language,
    char* out_text, int max_text_len,
    char* out_lang, int max_lang_len
) {
    if (out_text && max_text_len > 0) out_text[0] = '\0';
    if (out_lang && max_lang_len > 0) out_lang[0] = '\0';
    if (!h || !pcm_16k || n_samples <= 0) return -1;

    WhisperHandle* wh = static_cast<WhisperHandle*>(h);
    if (!wh->ctx) return -1;

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = wh->threads;
    wparams.translate = false;
    wparams.no_context = true;
    wparams.no_timestamps = true;
    wparams.single_segment = false;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;
    wparams.language = (language && *language && std::strcmp(language, "auto") != 0) ? language : "auto";

    if (whisper_full(wh->ctx, wparams, pcm_16k, n_samples) != 0) {
        return -1;
    }

    std::string combined;
    const int n_seg = whisper_full_n_segments(wh->ctx);
    for (int i = 0; i < n_seg; ++i) {
        const char* seg = whisper_full_get_segment_text(wh->ctx, i);
        if (seg && *seg) combined += seg;
    }

    std::string clean = strip_non_speech_tags(combined);
    if (out_text && max_text_len > 0) {
        int copy_len = std::min<int>(static_cast<int>(clean.size()), max_text_len - 1);
        if (copy_len > 0) std::memcpy(out_text, clean.data(), static_cast<size_t>(copy_len));
        out_text[copy_len] = '\0';
    }

    if (out_lang && max_lang_len > 0) {
        int lid = whisper_full_lang_id(wh->ctx);
        const char* lstr = whisper_lang_str(lid);
        if (lstr && *lstr) {
            std::snprintf(out_lang, static_cast<size_t>(max_lang_len), "%s", lstr);
        }
    }

    return static_cast<int>(clean.size());
}

void stt_whisper_destroy(stt_whisper_handle h) {
    if (!h) return;
    WhisperHandle* wh = static_cast<WhisperHandle*>(h);
    if (wh->ctx) {
        whisper_free(wh->ctx);
        wh->ctx = nullptr;
    }
    delete wh;
}

} // extern "C"
