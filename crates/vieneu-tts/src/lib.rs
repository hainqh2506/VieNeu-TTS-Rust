//! # `vieneu-tts` — Standalone Pure-Rust VieNeu-TTS v3 Turbo Engine
//!
//! 100% Python-free Vietnamese & bilingual Text-to-Speech and Zero-Shot Voice Cloning
//! powered by ONNX Runtime (`CUDAExecutionProvider` with automatic `CPUExecutionProvider`
//! fallback), pure-Rust `sea-g2p`, and streaming `MOSS-Audio-Tokenizer-Nano` (48 kHz).

pub mod demucs;
pub mod engine;
pub mod ort_runtime;

pub use engine::{
    AdaptiveDenoiseAction, CODEC_REVISION, CODEC_REPO, CODEC_SAMPLES_PER_FRAME,
    DEFAULT_IDLE_TIMEOUT_SECS, DownloadOptions, ENCODER_PAD_CODE, GapKind, ModelVariant,
    NativeVieNeuEngine, ORT_LINUX_COMPAT_VERSION, ORT_MACOS_COMPAT_VERSION,
    ORT_MACOS_X86_64_VERSION, ORT_RELEASE_VERSION, OrtDownloadFlavor,
    PresetVoice, PresetVoiceInfo, SeaG2pPipeline, SynthParams, VOICE_ENHANCED_REVISION,
    VOICE_MODEL, VOICE_MODEL_ENHANCED, VOICE_REVISION, VOICE_SAMPLE_RATE, VieNeuEngine,
    VieNeuTokenizer, VoiceProfile, apply_punc_norm, cosine_similarity, decide_adaptive_denoise,
    default_base_checkpoint_dir, default_codec_dir, default_enhanced_checkpoint_dir,
    download_models, download_models_with_options, has_standalone_voice_assets,
    load_preset_voice_catalog, load_preset_voice_infos_from_file, max_expected_frames,
    normalize_to_chunks_v3_with_gaps, pack_sentences_into_chunks, pad_to_codec_frame,
    phonemize_text_with_emotions, read_wav_any_mono_f32, resample_sinc_mono,
    resolve_preset_voices_json, resolve_sea_g2p_dict, run_worker_stdio,
    run_worker_stdio_with_idle_timeout, split_into_sentences, strip_encoder_pad_frame,
    syllable_count, vietnamese_to_slug, write_wav_pcm16_mono,
};

pub use ort_runtime::{
    KaldiWindow, WinJobObject, build_ort_session_device, cpu_threads, detect_installed_cuda_major,
    detect_linux_glibc_version, detect_macos_version, detect_music_prob_16k_sync, get_ort_env,
    has_cuda_onnx_provider, kaldi_fbank, linux_supports_ort_1_31, macos_supports_coreml_14_4,
    parse_glibc_version_str, parse_macos_version_str, preclean_models_dir, resolve_ffmpeg,
    resolve_home, resolve_onnxruntime_dll, resolve_onnxruntime_lib, trim_process_memory,
};
