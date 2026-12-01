#ifndef STT_WHISPER_H
#define STT_WHISPER_H

#if defined(_WIN32) && defined(STT_WHISPER_BUILD_SHARED)
    #define STT_WHISPER_API __declspec(dllexport)
#elif defined(_WIN32) && defined(STT_WHISPER_USE_SHARED)
    #define STT_WHISPER_API __declspec(dllimport)
#else
    #define STT_WHISPER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* stt_whisper_handle;

STT_WHISPER_API stt_whisper_handle stt_whisper_create();
STT_WHISPER_API int stt_whisper_init(stt_whisper_handle h, const char* model_path, int n_threads);
STT_WHISPER_API int stt_whisper_transcribe(
    stt_whisper_handle h,
    const float* pcm_16k,
    int n_samples,
    const char* language,
    char* out_text, int max_text_len,
    char* out_lang, int max_lang_len
);
STT_WHISPER_API void stt_whisper_destroy(stt_whisper_handle h);

#ifdef __cplusplus
}
#endif

#endif // STT_WHISPER_H
