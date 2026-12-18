//! Standalone ONNX Runtime dynamic loader, CUDA/cuDNN DLL discovery,
//! pure-Rust Kaldi Mel Filterbank, optional AudioSet music detector,
//! standalone FFmpeg lookup, and Windows JobObject helper.

use ort::{
    environment::Environment,
    ep::{self, ExecutionProvider as _},
    session::Session,
    value::Tensor,
};
use rustfft::{FftPlanner, num_complex::Complex};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    io::{self, Read as _},
    path::{Path, PathBuf},
    process::Child,
    sync::OnceLock,
};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE},
    System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    },
};

const AUDIOSET_SAMPLE_RATE: usize = 16_000;
const AUDIOSET_DEFAULT_SHA256: &str =
    "6739e480a4faf4651f60d2238b0eb8cd58bead2a07ae1da5e2fbc72e3f7c98a6";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KaldiWindow {
    Hanning,
    Povey,
}

// ============================================================================
// 1. Standalone Home Directory Discovery (`VIENEU_HOME` / exe / cwd)
// ============================================================================

fn looks_like_home(dir: &Path) -> bool {
    dir.join("models").is_dir()
        || dir.join("assets").join("voices_v3_turbo.json").is_file()
        || find_ort_lib_in_dir(&dir.join("runtime")).is_some()
}

fn ort_lib_filenames() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "libonnxruntime.dylib",
            "libonnxruntime.1.31.1.dylib",
            "libonnxruntime.1.23.2.dylib",
            "libonnxruntime.1.19.2.dylib",
            "libonnxruntime.1.dylib",
        ]
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        &[
            "libonnxruntime.so",
            "libonnxruntime.so.1.31.1",
            "libonnxruntime.so.1",
        ]
    }
}

pub(crate) fn is_versioned_unix_ort_lib(file_name: &str, target_os: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if !lower.starts_with("libonnxruntime.") || lower.contains("providers_") {
        return false;
    }
    match target_os {
        "macos" => lower.ends_with(".dylib"),
        "windows" => false,
        _ => lower.contains(".so."),
    }
}

fn find_ort_lib_in_dir(dir: &Path) -> Option<PathBuf> {
    for cand in ort_lib_candidates_in(dir) {
        if cand.is_file() {
            return Some(cand);
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if is_versioned_unix_ort_lib(name, std::env::consts::OS) {
            matches.push((name.to_string(), path));
        }
    }
    matches.sort_by(|a, b| b.0.cmp(&a.0));
    matches.into_iter().next().map(|(_, p)| p)
}

fn ort_cuda_provider_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "onnxruntime_providers_cuda.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libonnxruntime_providers_cuda.dylib"
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        "libonnxruntime_providers_cuda.so"
    }
}

fn ort_lib_candidates_in(dir: &Path) -> Vec<PathBuf> {
    ort_lib_filenames().iter().map(|f| dir.join(f)).collect()
}

/// Resolves the standalone `VieNeu-RS` root directory containing `models/` and `runtime/`.
/// Search order:
/// 1. Explicit `override_home` parameter
/// 2. `VIENEU_HOME` environment variable
/// 3. Ancestors of the current executable (e.g. `target/release/vieneu.exe` -> project root)
/// 4. Ancestors of the current working directory
pub fn resolve_home(override_home: Option<&Path>) -> PathBuf {
    if let Some(p) = override_home {
        if !p.as_os_str().is_empty() {
            return p.to_path_buf();
        }
    }
    if let Ok(env_home) = std::env::var("VIENEU_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            if looks_like_home(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            if looks_like_home(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
        return cwd;
    }
    PathBuf::from(".")
}

// ============================================================================
// 2. Standalone ONNX Runtime & CUDA/cuDNN DLL Discovery
// ============================================================================

/// Resolves standalone ONNX Runtime shared library (API 31 / 1.31.x, or API 23 / 1.23.x on macOS Intel)
/// across Windows (`onnxruntime.dll`), Linux (`libonnxruntime.so`), and macOS (`libonnxruntime.dylib`).
pub fn resolve_onnxruntime_lib(home: &Path) -> Option<PathBuf> {
    if let Ok(cfg) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(cfg.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut search_dirs = vec![home.join("runtime"), home.to_path_buf()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_dirs.push(dir.join("runtime"));
            search_dirs.push(dir.to_path_buf());
        }
    }
    for dir in search_dirs {
        if let Some(found) = find_ort_lib_in_dir(&dir) {
            return Some(found);
        }
    }
    None
}

/// Backward-compatible alias for [`resolve_onnxruntime_lib`].
pub fn resolve_onnxruntime_dll(home: &Path) -> Option<PathBuf> {
    resolve_onnxruntime_lib(home)
}

fn candidate_cuda_dirs(home: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("VIENEU_CUDA_LIB_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if p.is_dir() {
            dirs.push(p);
        }
    }
    let local_cuda = home.join("runtime").join("cuda");
    if local_cuda.is_dir() {
        dirs.push(local_cuda);
    }
    let local_rt = home.join("runtime");
    if local_rt.is_dir() {
        dirs.push(local_rt);
    }
    dirs
}

pub fn build_cuda_augmented_path(home: &Path) -> Option<std::ffi::OsString> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let rt_dir = home.join("runtime");
    if rt_dir.is_dir() {
        dirs.push(rt_dir);
    }
    for cand in candidate_cuda_dirs(home) {
        let has_cuda = cand.join("cudart64_13.dll").is_file()
            || cand.join("cudart64_12.dll").is_file()
            || cand.join("cudnn64_9.dll").is_file();
        if has_cuda && !dirs.contains(&cand) {
            dirs.push(cand);
        }
    }
    if dirs.is_empty() {
        return None;
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut combined: Vec<PathBuf> = dirs;
    for existing in std::env::split_paths(&current) {
        if !combined.contains(&existing) {
            combined.push(existing);
        }
    }
    std::env::join_paths(combined).ok()
}

fn ensure_cuda_dll_search_path(home: &Path) {
    static CUDA_PATH_INIT: OnceLock<()> = OnceLock::new();
    CUDA_PATH_INIT.get_or_init(|| {
        if let Some(joined) = build_cuda_augmented_path(home) {
            // SAFETY: Executed once inside `OnceLock` prior to dynamic ONNX/CUDA DLL load.
            unsafe {
                std::env::set_var("PATH", joined);
            }
        }
        #[cfg(windows)]
        {
            if let Some(cuda_dir) = candidate_cuda_dirs(home).into_iter().find(|cand| {
                cand.join("cudart64_13.dll").is_file()
                    || cand.join("cudart64_12.dll").is_file()
                    || cand.join("cudnn64_9.dll").is_file()
            }) {
                let wide: Vec<u16> = cuda_dir
                    .as_os_str()
                    .to_string_lossy()
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                // SAFETY: `wide` is NUL-terminated UTF-16 pointing to an existing directory.
                unsafe {
                    windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW(wide.as_ptr());
                }
            }
        }
    });
}

pub fn cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(6))
        .unwrap_or(4)
}

pub fn get_ort_env(home: &Path) -> Result<&'static Environment, String> {
    static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    let res = ORT_ENV.get_or_init(|| {
        ensure_cuda_dll_search_path(home);
        let primary_lib = ort_lib_filenames()[0];
        let dll = resolve_onnxruntime_lib(home).ok_or_else(|| {
            format!(
                "Không tìm thấy {primary_lib} tại {}/runtime/{primary_lib} (hoặc ORT_DYLIB_PATH).",
                home.display()
            )
        })?;
        let builder = ort::init_from(&dll)
            .map_err(|e| format!("Không nạp được {primary_lib} ({}): {e}", dll.display()))?;
        builder
            .with_name("vieneu-rs-onnx")
            .build()
            .map_err(|e| format!("Không khởi tạo được ONNX Runtime Environment: {e}"))
    });
    match res {
        Ok(env) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

pub fn has_cuda_onnx_provider(home: &Path) -> bool {
    ensure_cuda_dll_search_path(home);
    let Some(lib) = resolve_onnxruntime_lib(home) else {
        return false;
    };
    let sibling_cuda = lib
        .parent()
        .map(|p| p.join(ort_cuda_provider_filename()).is_file())
        .unwrap_or(false);
    if !sibling_cuda {
        return false;
    }
    if get_ort_env(home).is_err() {
        return false;
    }
    ep::CUDA::is_available().unwrap_or(false)
}

/// Builds an ONNX Runtime session attaching `CUDAExecutionProvider` (Heuristic cuDNN search)
/// when `want_cuda` is true and available, with transparent fallback to `CPUExecutionProvider`.
pub fn build_ort_session_device(
    home: &Path,
    model_path: &Path,
    want_cuda: bool,
    threads: usize,
) -> Result<(Session, bool), String> {
    let env = get_ort_env(home)?;
    if want_cuda && has_cuda_onnx_provider(home) {
        if let Ok(builder) = Session::builder(env) {
            if let Ok(mut builder) = builder.with_intra_threads(threads) {
                let cuda_ep = ep::CUDA::default()
                    .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic);
                if cuda_ep.register(&mut builder).is_ok() {
                    if let Ok(session) = builder.commit_from_file(model_path) {
                        return Ok((session, true));
                    }
                }
            }
        }
    }
    let session = Session::builder(env)
        .map_err(|e| format!("Không tạo được ONNX SessionBuilder: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("Không cấu hình được số luồng ONNX: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("Không nạp được model ONNX ({}): {e}", model_path.display()))?;
    Ok((session, false))
}

// ============================================================================
// 3. Preclean Manifest Verification & AudioSet Music Detector
// ============================================================================

pub fn preclean_models_dir(home: &Path) -> PathBuf {
    if let Ok(env) = std::env::var("VIENEU_PRECLEAN_MODELS") {
        let trimmed = env.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    home.join("models").join("preclean")
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str, err_msg: &str) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path).map_err(|_| err_msg.to_string())?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(err_msg.to_string());
    }
    let mut file = std::fs::File::open(path).map_err(|_| err_msg.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|_| err_msg.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
        return Err(err_msg.to_string());
    }
    Ok(())
}

pub fn verify_preclean_onnx(home: &Path, rel_key: &str) -> Result<PathBuf, String> {
    let models_dir = preclean_models_dir(home);
    let manifest_path = models_dir.join("onnx-manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|_| "Không tìm thấy models/preclean/onnx-manifest.json.".to_string())?;
    let manifest: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .map_err(|_| "Tệp onnx-manifest.json không hợp lệ.".to_string())?;
    let expected = manifest
        .get(rel_key)
        .and_then(|e| e.get("sha256"))
        .and_then(Value::as_str)
        .filter(|s| s.len() == 64)
        .ok_or_else(|| format!("Thiếu SHA-256 cho `{rel_key}` trong onnx-manifest.json."))?;

    let mut path = models_dir;
    for part in rel_key.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err("Khóa model ONNX không hợp lệ.".to_string());
        }
        path.push(part);
    }
    verify_file_sha256(
        &path,
        expected,
        &format!("Checksum model ONNX `{rel_key}` không khớp."),
    )?;
    Ok(path)
}

#[inline]
fn hz_to_mel(freq_hz: f64) -> f64 {
    1127.0 * (1.0 + freq_hz / 700.0).ln()
}

fn build_kaldi_mel_banks(num_mel_bins: usize) -> Vec<Vec<(usize, f32)>> {
    let num_fft_bins = 256usize;
    let fft_bin_width = AUDIOSET_SAMPLE_RATE as f64 / 512.0;
    let mel_low = hz_to_mel(20.0);
    let mel_high = hz_to_mel(8000.0);
    let mel_delta = (mel_high - mel_low) / (num_mel_bins + 1) as f64;

    let mut banks = Vec::with_capacity(num_mel_bins);
    for b in 0..num_mel_bins {
        let left_mel = mel_low + (b as f64) * mel_delta;
        let center_mel = mel_low + ((b + 1) as f64) * mel_delta;
        let right_mel = mel_low + ((b + 2) as f64) * mel_delta;
        let mut sparse = Vec::new();
        for k in 0..num_fft_bins {
            let m = hz_to_mel(k as f64 * fft_bin_width);
            let up = (m - left_mel) / (center_mel - left_mel);
            let down = (right_mel - m) / (right_mel - center_mel);
            let w = up.min(down);
            if w > 0.0 {
                sparse.push((k, w as f32));
            }
        }
        banks.push(sparse);
    }
    banks
}

fn build_kaldi_window(window_type: KaldiWindow, frame_length: usize) -> Vec<f32> {
    let denom = (frame_length.saturating_sub(1)).max(1) as f64;
    (0..frame_length)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / denom).cos();
            match window_type {
                KaldiWindow::Hanning => hann as f32,
                KaldiWindow::Povey => hann.max(0.0).powf(0.85) as f32,
            }
        })
        .collect()
}

/// Pure-Rust Kaldi Mel Filterbank matching `torchaudio.compliance.kaldi.fbank` (16 kHz).
pub fn kaldi_fbank(
    samples: &[f32],
    num_mel_bins: usize,
    window_type: KaldiWindow,
) -> (usize, Vec<f32>) {
    const FRAME_LEN: usize = 400;
    const FRAME_SHIFT: usize = 160;
    const FFT_SIZE: usize = 512;
    const PREEMPH: f32 = 0.97;

    if samples.len() < FRAME_LEN {
        return (0, Vec::new());
    }
    let num_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
    let window = build_kaldi_window(window_type, FRAME_LEN);
    let banks = build_kaldi_mel_banks(num_mel_bins);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    let mut out = Vec::with_capacity(num_frames * num_mel_bins);
    let mut centered = [0.0f32; FRAME_LEN];
    let mut fft_buf = [Complex::new(0.0f32, 0.0f32); FFT_SIZE];
    let mut power = [0.0f32; 256];

    for frame_idx in 0..num_frames {
        let start = frame_idx * FRAME_SHIFT;
        let slice = &samples[start..start + FRAME_LEN];

        let mean = slice.iter().copied().sum::<f32>() / (FRAME_LEN as f32);
        for i in 0..FRAME_LEN {
            centered[i] = slice[i] - mean;
        }

        fft_buf[0] = Complex::new(centered[0] * (1.0 - PREEMPH) * window[0], 0.0);
        for i in 1..FRAME_LEN {
            let val = (centered[i] - PREEMPH * centered[i - 1]) * window[i];
            fft_buf[i] = Complex::new(val, 0.0);
        }
        for slot in fft_buf.iter_mut().skip(FRAME_LEN) {
            *slot = Complex::new(0.0, 0.0);
        }

        fft.process(&mut fft_buf);
        for k in 0..256 {
            let c = fft_buf[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        for sparse in &banks {
            let mut energy = 0.0f32;
            for &(k, w) in sparse {
                energy += power[k] * w;
            }
            out.push(energy.max(f32::EPSILON).ln());
        }
    }

    (num_frames, out)
}

/// Synchronously estimates background music probability on a short 16 kHz mono clip
/// using local SHA-256-verified AudioSet ONNX classifier (returns `None` if absent).
pub fn detect_music_prob_16k_sync(home: &Path, audio_16k: &[f32]) -> Option<f32> {
    if audio_16k.len() < AUDIOSET_SAMPLE_RATE / 4 {
        return None;
    }
    let classifier_dir = preclean_models_dir(home).join("audioset");
    let model_path = classifier_dir.join("onnx").join("model_int8.onnx");
    let meta_ok = std::fs::symlink_metadata(&model_path)
        .map(|m| m.is_file() && !m.file_type().is_symlink())
        .unwrap_or(false);
    if !meta_ok {
        return None;
    }
    if verify_file_sha256(&model_path, AUDIOSET_DEFAULT_SHA256, "AudioSet SHA mismatch").is_err() {
        return None;
    }
    let preproc_path = classifier_dir.join("preprocessor_config.json");
    let preproc: Value = serde_json::from_str(&std::fs::read_to_string(&preproc_path).ok()?).ok()?;
    let mean = preproc.get("mean").and_then(Value::as_f64).unwrap_or(-4.2677393) as f32;
    let std_val = preproc.get("std").and_then(Value::as_f64).unwrap_or(4.5689974) as f32;
    let num_mel_bins = preproc.get("num_mel_bins").and_then(Value::as_u64).unwrap_or(128) as usize;
    let max_length = preproc.get("max_length").and_then(Value::as_u64).unwrap_or(1024) as usize;

    let env = get_ort_env(home).ok()?;
    let mut session = Session::builder(env)
        .ok()?
        .with_intra_threads(cpu_threads())
        .ok()?
        .commit_from_file(&model_path)
        .ok()?;

    let take = audio_16k.len().min(10 * AUDIOSET_SAMPLE_RATE + 3840);
    let (frames, fbank) = kaldi_fbank(&audio_16k[..take], num_mel_bins, KaldiWindow::Hanning);
    let total_elems = max_length * num_mel_bins;
    let mut input_buf = vec![0.0f32; total_elems];
    let copy_frames = frames.min(max_length);
    if copy_frames > 0 {
        let copy_len = copy_frames * num_mel_bins;
        input_buf[..copy_len].copy_from_slice(&fbank[..copy_len]);
    }
    let denom = std_val * 2.0;
    for v in &mut input_buf {
        *v = (*v - mean) / denom;
    }
    let input_tensor = Tensor::from_array(([1usize, max_length, num_mel_bins], input_buf)).ok()?;
    let outputs = session.run(ort::inputs![input_tensor]).ok()?;
    let (_, logits) = outputs[0].try_extract_tensor::<f32>().ok()?;
    if logits.len() <= 137 {
        return None;
    }
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x.clamp(-50.0, 50.0)).exp());
    let music = sigmoid(logits[137]);
    let accompaniment = [138usize, 139, 140, 217, 218, 219, 258, 259, 260, 261, 262]
        .into_iter()
        .filter(|&i| i < logits.len())
        .map(|i| sigmoid(logits[i]))
        .fold(0.0f32, f32::max);
    Some(music.max(accompaniment))
}

// ============================================================================
// 4. Standalone FFmpeg Lookup & Win32 JobObject
// ============================================================================

pub fn resolve_ffmpeg(home: &Path) -> Option<PathBuf> {
    if let Ok(cfg) = std::env::var("VIENEU_FFMPEG_PATH") {
        let p = PathBuf::from(cfg.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let runtime_bin = home
        .join("runtime")
        .join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
    if runtime_bin.is_file() {
        return Some(runtime_bin);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" });
        if let Ok(meta) = std::fs::metadata(&cand) {
            if meta.is_file() && meta.len() > 1_000_000 {
                return Some(cand);
            }
        }
    }
    None
}

/// Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Dropping this handle terminates assigned child processes (e.g. `ffmpeg.exe`).
pub struct WinJobObject {
    #[cfg(windows)]
    handle: usize,
}

impl WinJobObject {
    pub fn new() -> io::Result<Self> {
        #[cfg(windows)]
        {
            // SAFETY: Anonymous Job Object owned exclusively by this struct.
            let handle: HANDLE = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(err);
            }
            Ok(Self {
                handle: handle as usize,
            })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {})
        }
    }

    pub fn assign_std_child(&self, child: &Child) -> io::Result<()> {
        #[cfg(windows)]
        {
            let process_handle = child.as_raw_handle();
            if process_handle.is_null() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "null handle"));
            }
            let ok = unsafe {
                AssignProcessToJobObject(self.handle as HANDLE, process_handle as HANDLE)
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(())
        }
    }
}

impl Drop for WinJobObject {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.handle != 0 {
            unsafe {
                CloseHandle(self.handle as HANDLE);
            }
            self.handle = 0;
        }
    }
}

/// Parses a macOS version string such as `"14.4.1"`, `"13.6"`, or `"15"` into `(major, minor)`.
pub fn parse_macos_version_str(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split('.');
    let major: u32 = parts.next()?.trim().parse().ok()?;
    if major < 10 {
        return None;
    }
    let minor: u32 = match parts.next() {
        Some(s) => s.trim().parse().ok()?,
        None => 0,
    };
    Some((major, minor))
}

/// Returns `true` when the macOS version is `14.4` (Sonoma 14.4) or newer, where `CoreML.framework`
/// exports `MLComputePlan` and `MLOptimizationHints` required by ONNX Runtime `>= 1.21` macOS dylibs.
pub fn macos_supports_coreml_14_4(ver: Option<(u32, u32)>) -> bool {
    matches!(ver, Some((maj, min)) if maj > 14 || (maj == 14 && min >= 4))
}

/// Detects the running macOS `(major, minor)` version via `sw_vers -productVersion` (with
/// `SystemVersion.plist` fallback). Respects `VIENEU_MACOS_VERSION` override when set.
pub fn detect_macos_version() -> Option<(u32, u32)> {
    if let Ok(env_ver) = std::env::var("VIENEU_MACOS_VERSION") {
        let trimmed = env_ver.trim();
        if !trimmed.is_empty() {
            return parse_macos_version_str(trimmed);
        }
    }
    #[cfg(target_os = "macos")]
    {
        static MACOS_VER: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        *MACOS_VER.get_or_init(|| {
            if let Ok(out) = std::process::Command::new("sw_vers")
                .arg("-productVersion")
                .output()
            {
                if out.status.success() {
                    if let Ok(s) = std::str::from_utf8(&out.stdout) {
                        if let Some(v) = parse_macos_version_str(s) {
                            return Some(v);
                        }
                    }
                }
            }
            if let Ok(plist) =
                std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            {
                if let Some(pos) = plist.find("ProductVersion") {
                    let rest = &plist[pos..];
                    if let Some(s_start) = rest.find("<string>") {
                        let after = &rest[s_start + "<string>".len()..];
                        if let Some(s_end) = after.find("</string>") {
                            return parse_macos_version_str(&after[..s_end]);
                        }
                    }
                }
            }
            None
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Hints the OS C/system heap allocator to return freed memory pages back to the OS kernel
/// immediately after dropping ONNX Runtime sessions and model weight buffers.
pub fn trim_process_memory() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
        // SAFETY: `GetProcessHeap` returns the current process heap handle; `HeapCompact` with
        // flags=0 coalesces and decommits unused free blocks safely.
        unsafe {
            let heap = GetProcessHeap();
            if !heap.is_null() {
                let _ = HeapCompact(heap, 0);
            }
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: Standard glibc function releasing free heap pages back to the kernel.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
        }
        // SAFETY: Standard libSystem malloc API; NULL zone relieves all process malloc zones.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}
