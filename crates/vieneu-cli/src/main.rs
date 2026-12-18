mod server;

use rand::{SeedableRng, rngs::StdRng};
use serde_json::Value;
use std::{
    io::{self, Write as _},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};
use vieneu_tts::{
    DownloadOptions, ModelVariant, OrtDownloadFlavor, SeaG2pPipeline, SynthParams,
    VOICE_SAMPLE_RATE, VieNeuEngine, VieNeuTokenizer, VoiceProfile, cpu_threads,
    default_base_checkpoint_dir, default_codec_dir, default_enhanced_checkpoint_dir,
    download_models_with_options, has_cuda_onnx_provider, max_expected_frames,
    normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions, preclean_models_dir,
    resolve_ffmpeg, resolve_home, resolve_onnxruntime_lib, resolve_preset_voices_json,
    resolve_sea_g2p_dict, run_worker_stdio, syllable_count, write_wav_pcm16_mono,
};

fn print_usage() {
    println!(
        r#"VieNeu-TTS-Rust v{ver} — Pure-Rust VieNeu-TTS v3 Turbo (CLI + OpenAI HTTP API)

CÁCH DÙNG:
  vieneu <lệnh> [tuỳ chọn]

CÁC LỆNH:
  serve      Khởi chạy HTTP API Server chuẩn OpenAI (/v1/audio/speech, streaming, voice clone)
  download   Tải model từ HuggingFace + sea_g2p.bin + ONNX Runtime v1.31.1 (không cần Python)
  info       Kiểm tra đường dẫn home, ONNX Runtime CUDA GPU và trạng thái model
  voices     Liệt kê toàn bộ giọng tiếng Việt có sẵn
  g2p        Chuẩn hoá văn bản, chia đoạn, phiên âm IPA và mã hoá token BPE
  speak      Tổng hợp giọng đọc (batch) ra tệp WAV 48 kHz mono
  stream     Tổng hợp cuốn chiếu độ trễ thấp (MOSS decode_step) ra WAV hoặc --raw-stdout
  clone      Nhân bản giọng từ tệp mẫu (.wav/.mp3/.m4a), xuất hồ sơ .json và chấm điểm SECS
  worker     Chạy daemon JSON-lines qua stdin/stdout (giữ nóng model trên VRAM)

TUỲ CHỌN CHUNG:
  --home <dir>            Ghi đè thư mục gốc (mặc định tự dò VIENEU_HOME / cạnh exe / cwd)
  --model <enhanced|base> Chọn checkpoint (mặc định: enhanced)
  --checkpoint <dir>      Trỏ tới thư mục checkpoint tuỳ chỉnh chứa onnx_update/
  --auto-download         Tự động tải model từ HuggingFace & ORT nếu thư mục models/ còn trống
  --cpu                   Ép chạy CPU (mặc định tự dùng GPU CUDA nếu sẵn sàng)
  --threads <N>           Số luồng ONNX intra-op (0 = tự động)
  --seed <u64>            Hạt giống ngẫu nhiên để tái lập kết quả

VÍ DỤ NHANH:
  vieneu download --model enhanced --ort auto
  vieneu serve --host 127.0.0.1 --port 8080
  vieneu speak -v "Hải Đăng" -t "Xin chào từ VieNeu Rust!" -o out.wav
  vieneu clone --ref sample.wav --save-voice my.json --name "GiongToi" -t "Thử giọng nhân bản." -o clone.wav
  vieneu stream --voice-file my.json -t "Đoạn phát trực tiếp độ trễ thấp." -o stream.wav
"#,
        ver = env!("CARGO_PKG_VERSION")
    );
}

struct CommonOpts {
    home_override: Option<PathBuf>,
    variant: ModelVariant,
    want_cuda: bool,
    auto_download: bool,
    threads: usize,
    seed: Option<u64>,
    params: SynthParams,
}

impl Default for CommonOpts {
    fn default() -> Self {
        Self {
            home_override: None,
            variant: ModelVariant::Enhanced,
            want_cuda: true,
            auto_download: false,
            threads: 0,
            seed: None,
            params: SynthParams::default(),
        }
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("Thiếu giá trị cho tham số `{flag}`."));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn try_parse_common(
    args: &[String],
    i: &mut usize,
    common: &mut CommonOpts,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--home" => {
            common.home_override = Some(PathBuf::from(next_val(args, i, "--home")?));
            Ok(true)
        }
        "--model" | "-m" => {
            let raw = next_val(args, i, "--model")?;
            common.variant = ModelVariant::from_label(raw)?;
            Ok(true)
        }
        "--checkpoint" => {
            let raw = next_val(args, i, "--checkpoint")?;
            common.variant = ModelVariant::Custom(PathBuf::from(raw));
            Ok(true)
        }
        "--auto-download" => {
            common.auto_download = true;
            Ok(true)
        }
        "--cpu" => {
            common.want_cuda = false;
            Ok(true)
        }
        "--cuda" | "--gpu" => {
            common.want_cuda = true;
            Ok(true)
        }
        "--threads" => {
            let v: usize = next_val(args, i, "--threads")?
                .parse()
                .map_err(|_| "--threads phải là số nguyên không âm.".to_string())?;
            common.threads = v;
            Ok(true)
        }
        "--seed" => {
            let v: u64 = next_val(args, i, "--seed")?
                .parse()
                .map_err(|_| "--seed phải là số nguyên không âm.".to_string())?;
            common.seed = Some(v);
            Ok(true)
        }
        "--temp" | "--temperature" => {
            let v: f32 = next_val(args, i, "--temp")?
                .parse()
                .map_err(|_| "--temp phải là số thực (0.0 - 1.5).".to_string())?;
            common.params.temperature = v.clamp(0.0, 1.5);
            Ok(true)
        }
        "--top-k" => {
            let v: usize = next_val(args, i, "--top-k")?
                .parse()
                .map_err(|_| "--top-k phải là số nguyên.".to_string())?;
            common.params.top_k = v.min(100);
            Ok(true)
        }
        "--top-p" => {
            let v: f32 = next_val(args, i, "--top-p")?
                .parse()
                .map_err(|_| "--top-p phải là số thực (0.1 - 1.0).".to_string())?;
            common.params.top_p = v.clamp(0.1, 1.0);
            Ok(true)
        }
        "--rep-penalty" => {
            let v: f32 = next_val(args, i, "--rep-penalty")?
                .parse()
                .map_err(|_| "--rep-penalty phải là số thực (1.0 - 2.0).".to_string())?;
            common.params.repetition_penalty = v.clamp(1.0, 2.0);
            Ok(true)
        }
        "--max-chars" => {
            let v: usize = next_val(args, i, "--max-chars")?
                .parse()
                .map_err(|_| "--max-chars phải là số nguyên.".to_string())?;
            common.params.max_chars = v.clamp(60, 400);
            Ok(true)
        }
        "--babble-retries" => {
            let v: usize = next_val(args, i, "--babble-retries")?
                .parse()
                .map_err(|_| "--babble-retries phải là số nguyên (0-3).".to_string())?;
            common.params.babble_retries = v.min(3);
            Ok(true)
        }
        "--no-denoise" => {
            common.params.denoise = false;
            Ok(true)
        }
        "--no-ref-codes" => {
            common.params.use_ref_codes = false;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn ensure_models_if_requested(home: &Path, common: &CommonOpts) -> Result<(), String> {
    if !common.auto_download {
        return Ok(());
    }
    let ckpt_ready = common
        .variant
        .resolve_checkpoint_dir(home)
        .join("onnx_update")
        .join("vieneu_prefill.onnx")
        .is_file();
    let codec_ready = default_codec_dir(home)
        .join("moss_audio_tokenizer_decode_full.onnx")
        .is_file();
    let g2p_ready = resolve_sea_g2p_dict(home).is_some();
    let ort_ready = resolve_onnxruntime_lib(home).is_some();
    if ckpt_ready && codec_ready && g2p_ready && ort_ready {
        return Ok(());
    }
    eprintln!("[auto-download] Đang tải model còn thiếu từ HuggingFace vào {} ...", home.display());
    let opts = DownloadOptions {
        include_enhanced: matches!(common.variant, ModelVariant::Enhanced),
        include_base: matches!(common.variant, ModelVariant::Base),
        ..DownloadOptions::default()
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    rt.block_on(download_models_with_options(home, &opts))?;
    Ok(())
}

fn load_input_text(text_opt: Option<String>, file_opt: Option<PathBuf>) -> Result<String, String> {
    if let Some(t) = text_opt {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    if let Some(p) = file_opt {
        let raw = std::fs::read_to_string(&p)
            .map_err(|e| format!("Không đọc được tệp văn bản {}: {e}", p.display()))?;
        let trimmed = raw.trim_start_matches('\u{feff}').trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Err("Thiếu văn bản đầu vào (truyền `-t \"...\"` hoặc `-f input.txt`).".to_string())
}

fn normalize_peak(samples: &mut [f32]) {
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 0.98 {
        let scale = 0.98 / peak;
        for x in samples {
            *x *= scale;
        }
    }
}

fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    }
}

fn resolve_voice_inputs(
    engine: &VieNeuEngine,
    voice_name: Option<&str>,
    voice_file: Option<&Path>,
) -> Result<(Vec<f32>, Option<Vec<Vec<i64>>>, bool, String), String> {
    if let Some(vf) = voice_file {
        let profile = VoiceProfile::load_from_file(vf)?;
        return Ok((
            profile.speaker_emb,
            profile.codes,
            true,
            format!("profile:{}", profile.name),
        ));
    }
    let preset = engine
        .resolve_preset_voice(voice_name)
        .ok_or_else(|| {
            format!(
                "Không tìm thấy giọng `{}`. Chạy `vieneu voices` để xem danh sách.",
                voice_name.unwrap_or("<mặc định>")
            )
        })?;
    let label = voice_name
        .or_else(|| engine.default_voice_name())
        .unwrap_or("default")
        .to_string();
    Ok((preset.speaker_emb.clone(), preset.codes.clone(), false, label))
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("Tham số không hỗ trợ cho `info`: {}", args[i]));
        }
        i += 1;
    }
    let home = resolve_home(common.home_override.as_deref());
    let ort_lib = resolve_onnxruntime_lib(&home);
    let cuda_ok = has_cuda_onnx_provider(&home);
    let ffmpeg = resolve_ffmpeg(&home);
    let dict = resolve_sea_g2p_dict(&home);
    let voices_json = resolve_preset_voices_json(&home);
    let enh_dir = default_enhanced_checkpoint_dir(&home);
    let base_dir = default_base_checkpoint_dir(&home);
    let codec_dir = default_codec_dir(&home);
    let preclean = preclean_models_dir(&home);

    let voice_count = voices_json
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| v.get("presets").and_then(Value::as_object).map(|m| m.len()))
        .unwrap_or(0);

    println!("VieNeu-TTS-Rust v{}", env!("CARGO_PKG_VERSION"));
    println!("Home dir        : {}", home.display());
    println!(
        "ONNX Runtime    : {}",
        ort_lib
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "KHÔNG TÌM THẤY (chạy `vieneu download --ort auto`)".to_string())
    );
    println!("CUDA available  : {} (CPU threads: {})", cuda_ok, cpu_threads());
    println!(
        "FFmpeg helper   : {}",
        ffmpeg
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "không có (chỉ đọc WAV trực tiếp)".to_string())
    );
    println!(
        "sea_g2p.bin     : {}",
        dict.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "THIẾU (chạy `vieneu download`)".to_string())
    );
    println!(
        "Preset voices   : {} ({})",
        voice_count,
        voices_json
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "THIẾU".to_string())
    );
    println!(
        "Model Enhanced  : {} ({})",
        enh_dir.join("onnx_update").join("vieneu_prefill.onnx").is_file(),
        enh_dir.display()
    );
    println!(
        "Model Base      : {} ({})",
        base_dir.join("onnx_update").join("vieneu_prefill.onnx").is_file(),
        base_dir.display()
    );
    println!(
        "Codec MOSS ONNX : {} ({})",
        codec_dir.join("moss_audio_tokenizer_decode_full.onnx").is_file(),
        codec_dir.display()
    );
    println!(
        "Preclean (BGM)  : AudioSet={}, Demucs={} ({})",
        preclean.join("audioset").join("onnx").join("model_int8.onnx").is_file(),
        preclean.join("demucs").join("htdemucs_ft_vocals.onnx").is_file(),
        preclean.display()
    );
    Ok(())
}

fn cmd_voices(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("Tham số không hỗ trợ cho `voices`: {}", args[i]));
        }
        i += 1;
    }
    let home = resolve_home(common.home_override.as_deref());
    let path = resolve_preset_voices_json(&home)
        .ok_or_else(|| "Không tìm thấy voices_v3_turbo.json.".to_string())?;
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .map_err(|e| format!("JSON voices không hợp lệ: {e}"))?;
    let default_name = val.get("default_voice").and_then(Value::as_str);
    let presets = val
        .get("presets")
        .and_then(Value::as_object)
        .ok_or_else(|| "Thiếu trường `presets` trong voices_v3_turbo.json.".to_string())?;
    let mut names: Vec<&str> = presets.keys().map(String::as_str).collect();
    names.sort();
    println!("Danh sách {} giọng đọc có sẵn ({}):", names.len(), path.display());
    for (idx, name) in names.iter().enumerate() {
        let marker = if default_name == Some(*name) {
            "  [mặc định]"
        } else {
            ""
        };
        let has_codes = presets
            .get(*name)
            .and_then(|v| v.get("codes"))
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        println!("  {:>2}. {:<24} (codes: {} frames){}", idx + 1, name, has_codes, marker);
    }
    Ok(())
}

fn cmd_g2p(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_parts.push(next_val(args, &mut i, "--text")?.to_string()),
            other if other.starts_with('-') => {
                return Err(format!("Tham số không hỗ trợ cho `g2p`: {other}"));
            }
            other => text_parts.push(other.to_string()),
        }
        i += 1;
    }
    let text = text_parts.join(" ").trim().to_string();
    if text.is_empty() {
        return Err("Cần truyền văn bản cho lệnh `g2p`, ví dụ: vieneu g2p \"Xin chào!\"".to_string());
    }
    let home = resolve_home(common.home_override.as_deref());
    let dict = resolve_sea_g2p_dict(&home)
        .ok_or_else(|| "Không tìm thấy models/sea_g2p.bin (chạy `vieneu download`).".to_string())?;
    let g2p = SeaG2pPipeline::open(&dict)?;
    let (chunks, gaps) = normalize_to_chunks_v3_with_gaps(&g2p, &text, common.params.max_chars, 20);
    let ckpt = common.variant.resolve_checkpoint_dir(&home);
    let tok_path = ckpt.join("onnx_update").join("tokenizer.json");
    let tok = if tok_path.is_file() {
        VieNeuTokenizer::from_file(&tok_path).ok()
    } else {
        None
    };

    println!("Input : {text}");
    println!("Chunks: {} (gaps: {:?})", chunks.len(), gaps);
    for (idx, chunk) in chunks.iter().enumerate() {
        let ph = phonemize_text_with_emotions(&g2p, chunk);
        let syl = syllable_count(&ph);
        let cap = max_expected_frames(&ph);
        println!("\n[Chunk #{}]", idx + 1);
        println!("  Normalized : {chunk}");
        println!("  Phonemes   : {ph}");
        println!("  Syllables  : {syl} | Frame cap: {cap}");
        if let Some(ref tokenizer) = tok {
            let ids = tokenizer.encode(&ph);
            println!("  Token IDs  : {} tokens -> {:?}", ids.len(), ids);
        }
    }
    Ok(())
}

fn cmd_speak(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut voice_opt: Option<String> = None;
    let mut voice_file_opt: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "-v" | "--voice" => voice_opt = Some(next_val(args, &mut i, "--voice")?.to_string()),
            "--voice-file" => {
                voice_file_opt = Some(PathBuf::from(next_val(args, &mut i, "--voice-file")?))
            }
            other => return Err(format!("Tham số không hỗ trợ cho `speak`: {other}")),
        }
        i += 1;
    }

    let text = load_input_text(text_opt, file_opt)?;
    let out_path = out_opt.unwrap_or_else(|| PathBuf::from("output.wav"));
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common)?;

    let t_load = Instant::now();
    let mut engine =
        VieNeuEngine::load_variant(&home, &common.variant, common.threads, common.want_cuda)?;
    let load_ms = t_load.elapsed().as_millis();

    let (spk_emb, ref_codes, is_cloning, voice_label) =
        resolve_voice_inputs(&engine, voice_opt.as_deref(), voice_file_opt.as_deref())?;

    let mut rng = make_rng(common.seed);
    let t_synth = Instant::now();
    let mut wav = engine.infer_text(
        &text,
        &spk_emb,
        ref_codes.as_deref(),
        &common.params,
        is_cloning,
        &mut rng,
    )?;
    let synth_ms = t_synth.elapsed().as_millis();
    normalize_peak(&mut wav);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
        }
    }
    write_wav_pcm16_mono(&out_path, &wav, VOICE_SAMPLE_RATE)?;

    let dur_s = wav.len() as f64 / VOICE_SAMPLE_RATE as f64;
    let rtf = if dur_s > 0.0 {
        (synth_ms as f64 / 1000.0) / dur_s
    } else {
        0.0
    };
    println!(
        "Hoàn tất -> {} | {:.2}s audio @ {} Hz | load={} ms | synth={} ms | RTF={:.3} | {} | {} | voice={}",
        out_path.display(),
        dur_s,
        VOICE_SAMPLE_RATE,
        load_ms,
        synth_ms,
        rtf,
        engine.backend_label,
        engine.model_name(),
        voice_label
    );
    Ok(())
}

fn cmd_stream(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut raw_stdout = false;
    let mut voice_opt: Option<String> = None;
    let mut voice_file_opt: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "--raw-stdout" => raw_stdout = true,
            "-v" | "--voice" => voice_opt = Some(next_val(args, &mut i, "--voice")?.to_string()),
            "--voice-file" => {
                voice_file_opt = Some(PathBuf::from(next_val(args, &mut i, "--voice-file")?))
            }
            other => return Err(format!("Tham số không hỗ trợ cho `stream`: {other}")),
        }
        i += 1;
    }

    let text = load_input_text(text_opt, file_opt)?;
    if out_opt.is_none() && !raw_stdout {
        out_opt = Some(PathBuf::from("stream.wav"));
    }
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common)?;

    let t_load = Instant::now();
    let mut engine =
        VieNeuEngine::load_variant(&home, &common.variant, common.threads, common.want_cuda)?;
    let load_ms = t_load.elapsed().as_millis();

    let (spk_emb, ref_codes, _is_cloning, voice_label) =
        resolve_voice_inputs(&engine, voice_opt.as_deref(), voice_file_opt.as_deref())?;

    let mut rng = make_rng(common.seed);
    let t_synth = Instant::now();
    let mut first_ms: Option<u128> = None;
    let mut chunks_emitted = 0usize;
    let mut all_samples: Vec<f32> = Vec::new();
    let stdout = io::stdout();

    engine.infer_stream_text(
        &text,
        &spk_emb,
        ref_codes.as_deref(),
        &common.params,
        &mut rng,
        |chunk| {
            if chunk.is_empty() {
                return Ok(());
            }
            if first_ms.is_none() {
                first_ms = Some(t_synth.elapsed().as_millis());
            }
            chunks_emitted += 1;
            if raw_stdout {
                let mut pcm = Vec::with_capacity(chunk.len() * 2);
                for &s in chunk {
                    let q = (s.clamp(-0.98, 0.98) * 32767.0).clamp(-32768.0, 32767.0) as i16;
                    pcm.extend_from_slice(&q.to_le_bytes());
                }
                let mut lock = stdout.lock();
                lock.write_all(&pcm).map_err(|e| format!("stdout write error: {e}"))?;
                lock.flush().map_err(|e| format!("stdout flush error: {e}"))?;
            }
            all_samples.extend_from_slice(chunk);
            Ok(())
        },
    )?;

    let synth_ms = t_synth.elapsed().as_millis();
    if let Some(ref out_path) = out_opt {
        normalize_peak(&mut all_samples);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
            }
        }
        write_wav_pcm16_mono(out_path, &all_samples, VOICE_SAMPLE_RATE)?;
    }

    let dur_s = all_samples.len() as f64 / VOICE_SAMPLE_RATE as f64;
    let rtf = if dur_s > 0.0 {
        (synth_ms as f64 / 1000.0) / dur_s
    } else {
        0.0
    };
    let summary = format!(
        "Stream xong | {:.2}s audio ({} chunks) | load={} ms | first_audio={} ms | total={} ms | RTF={:.3} | {} | voice={}",
        dur_s,
        chunks_emitted,
        load_ms,
        first_ms.unwrap_or(0),
        synth_ms,
        rtf,
        engine.backend_label,
        voice_label
    );
    if raw_stdout {
        eprintln!("{summary}");
    } else if let Some(ref out_path) = out_opt {
        println!("{summary} -> {}", out_path.display());
    } else {
        println!("{summary}");
    }
    Ok(())
}

fn cmd_clone(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut ref_opt: Option<PathBuf> = None;
    let mut text_opt: Option<String> = None;
    let mut file_opt: Option<PathBuf> = None;
    let mut out_opt: Option<PathBuf> = None;
    let mut save_voice_opt: Option<PathBuf> = None;
    let mut name_opt: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--ref" | "-r" => ref_opt = Some(PathBuf::from(next_val(args, &mut i, "--ref")?)),
            "-t" | "--text" => text_opt = Some(next_val(args, &mut i, "--text")?.to_string()),
            "-f" | "--file" => file_opt = Some(PathBuf::from(next_val(args, &mut i, "--file")?)),
            "-o" | "--out" | "--output" => {
                out_opt = Some(PathBuf::from(next_val(args, &mut i, "--out")?))
            }
            "--save-voice" => {
                save_voice_opt = Some(PathBuf::from(next_val(args, &mut i, "--save-voice")?))
            }
            "--name" => name_opt = Some(next_val(args, &mut i, "--name")?.to_string()),
            other => return Err(format!("Tham số không hỗ trợ cho `clone`: {other}")),
        }
        i += 1;
    }

    let ref_path = ref_opt
        .ok_or_else(|| "Thiếu tệp giọng mẫu `--ref <sample.wav|mp3|m4a>`.".to_string())?;
    let has_text = text_opt.is_some() || file_opt.is_some();
    if !has_text && save_voice_opt.is_none() {
        return Err(
            "Cần truyền `-t \"...\"` (để tổng hợp) và/hoặc `--save-voice profile.json` (để lưu hồ sơ giọng)."
                .to_string(),
        );
    }

    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common)?;

    let t_load = Instant::now();
    let mut engine =
        VieNeuEngine::load_variant(&home, &common.variant, common.threads, common.want_cuda)?;
    let load_ms = t_load.elapsed().as_millis();

    let profile_name = name_opt.unwrap_or_else(|| {
        ref_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cloned")
            .to_string()
    });

    let t_enroll = Instant::now();
    let profile = engine.enroll_voice_profile(
        &ref_path,
        &profile_name,
        common.params.denoise,
        common.params.use_ref_codes,
    )?;
    let enroll_ms = t_enroll.elapsed().as_millis();
    let raw_ref_emb = engine
        .last_raw_reference_emb()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| profile.speaker_emb.clone());

    if let Some(ref save_path) = save_voice_opt {
        profile.save_to_file(save_path)?;
        println!(
            "Đã lưu hồ sơ giọng `{}` -> {} (emb={}d, codes={} frames, enroll={} ms)",
            profile.name,
            save_path.display(),
            profile.speaker_emb.len(),
            profile.codes.as_ref().map(|c| c.len()).unwrap_or(0),
            enroll_ms
        );
    }

    if has_text {
        let text = load_input_text(text_opt, file_opt)?;
        let out_path = out_opt.unwrap_or_else(|| PathBuf::from("cloned.wav"));
        let mut rng = make_rng(common.seed);
        let t_synth = Instant::now();
        let mut wav = engine.infer_text(
            &text,
            &profile.speaker_emb,
            profile.codes.as_deref(),
            &common.params,
            true,
            &mut rng,
        )?;
        let synth_ms = t_synth.elapsed().as_millis();
        normalize_peak(&mut wav);

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
            }
        }
        write_wav_pcm16_mono(&out_path, &wav, VOICE_SAMPLE_RATE)?;

        let secs = engine
            .measure_similarity_to_emb(&wav, VOICE_SAMPLE_RATE, &raw_ref_emb)
            .unwrap_or(0.0);
        let dur_s = wav.len() as f64 / VOICE_SAMPLE_RATE as f64;
        let rtf = if dur_s > 0.0 {
            (synth_ms as f64 / 1000.0) / dur_s
        } else {
            0.0
        };
        println!(
            "Clone xong -> {} | {:.2}s audio | SECS={:.3} | load={} ms | enroll={} ms | synth={} ms | RTF={:.3} | {} | {}",
            out_path.display(),
            dur_s,
            secs,
            load_ms,
            enroll_ms,
            synth_ms,
            rtf,
            engine.backend_label,
            engine.model_name()
        );
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut common = CommonOpts::default();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut api_key = std::env::var("VIENEU_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut i = 0;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" | "-H" => host = next_val(args, &mut i, "--host")?.to_string(),
            "--port" | "-p" => {
                port = next_val(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "--port phải là số từ 1 đến 65535.".to_string())?;
            }
            "--api-key" => {
                let k = next_val(args, &mut i, "--api-key")?.trim().to_string();
                api_key = if k.is_empty() { None } else { Some(k) };
            }
            other => return Err(format!("Tham số không hỗ trợ cho `serve`: {other}")),
        }
        i += 1;
    }

    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common)?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    rt.block_on(server::run_http_server(server::ServerConfig {
        home,
        host,
        port,
        variant: common.variant,
        want_cuda: common.want_cuda,
        threads: common.threads,
        api_key,
    }))
}

fn cmd_worker(args: &[String]) -> Result<i32, String> {
    let mut common = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("Tham số không hỗ trợ cho `worker`: {}", args[i]));
        }
        i += 1;
    }
    let home = resolve_home(common.home_override.as_deref());
    ensure_models_if_requested(&home, &common)?;
    Ok(run_worker_stdio(&home, common.variant, common.want_cuda))
}

fn cmd_download(args: &[String]) -> Result<(), String> {
    let mut home_override: Option<PathBuf> = None;
    let mut target = "enhanced".to_string();
    let mut opts = DownloadOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--home" => home_override = Some(PathBuf::from(next_val(args, &mut i, "--home")?)),
            "--model" | "-m" => target = next_val(args, &mut i, "--model")?.to_ascii_lowercase(),
            "--hf-repo" => {
                opts.custom_hf_repo = Some(next_val(args, &mut i, "--hf-repo")?.to_string())
            }
            "--hf-rev" => {
                opts.custom_hf_rev = Some(next_val(args, &mut i, "--hf-rev")?.to_string())
            }
            "--hf-endpoint" => {
                opts.hf_endpoint = next_val(args, &mut i, "--hf-endpoint")?
                    .trim_end_matches('/')
                    .to_string()
            }
            "--hf-token" => {
                opts.hf_token = Some(next_val(args, &mut i, "--hf-token")?.to_string())
            }
            "--ort" => {
                opts.ort_flavor = OrtDownloadFlavor::from_label(next_val(args, &mut i, "--ort")?)?;
            }
            other => return Err(format!("Tham số không hỗ trợ cho `download`: {other}")),
        }
        i += 1;
    }
    if opts.custom_hf_repo.is_some() {
        opts.include_enhanced = false;
        opts.include_base = false;
    } else {
        match target.as_str() {
            "enhanced" => {
                opts.include_enhanced = true;
                opts.include_base = false;
            }
            "base" => {
                opts.include_enhanced = false;
                opts.include_base = true;
            }
            "all" | "both" => {
                opts.include_enhanced = true;
                opts.include_base = true;
            }
            _ => {
                return Err(
                    "Giá trị `--model` cho `download` phải là `enhanced`, `base` hoặc `all`."
                        .to_string(),
                );
            }
        }
    }
    let home = resolve_home(home_override.as_deref());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Không khởi tạo được Tokio runtime: {e}"))?;
    let manifest = rt.block_on(download_models_with_options(&home, &opts))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).unwrap_or_default()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "-V" | "--version" | "version" => {
            println!("vieneu-cli {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "serve" => finish(cmd_serve(rest)),
        "info" => finish(cmd_info(rest)),
        "voices" => finish(cmd_voices(rest)),
        "g2p" => finish(cmd_g2p(rest)),
        "speak" => finish(cmd_speak(rest)),
        "stream" => finish(cmd_stream(rest)),
        "clone" => finish(cmd_clone(rest)),
        "worker" => match cmd_worker(rest) {
            Ok(0) => ExitCode::SUCCESS,
            Ok(_) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("[lỗi] {e}");
                ExitCode::FAILURE
            }
        },
        "download" => finish(cmd_download(rest)),
        other => {
            eprintln!("[lỗi] Không nhận diện được lệnh `{other}`. Chạy `vieneu --help` để xem hướng dẫn.");
            ExitCode::FAILURE
        }
    }
}

fn finish(res: Result<(), String>) -> ExitCode {
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[lỗi] {e}");
            ExitCode::FAILURE
        }
    }
}
