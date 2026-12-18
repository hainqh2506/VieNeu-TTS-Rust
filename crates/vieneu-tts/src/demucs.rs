//! Standalone Native Rust HTDemucs (`htdemucs_ft_vocals.onnx`) vocal isolation
//! for stripping background music from noisy voice-cloning reference audio clips.

use ort::{session::Session, value::Tensor};
use rustfft::{FftPlanner, num_complex::Complex};
use std::{f64::consts::PI, path::Path};

use crate::ort_runtime::{
    build_ort_session_device, cpu_threads, has_cuda_onnx_provider, verify_preclean_onnx,
};

pub const DEMUCS_SAMPLE_RATE: usize = 44_100;
pub const DEMUCS_SEGMENT_LEN: usize = 343_980; // 7.8s @ 44.1 kHz
const DEMUCS_NFFT: usize = 4096;
const DEMUCS_HOP: usize = 1024;
const DEMUCS_FRAMES: usize = 336;
const DEMUCS_FREQS: usize = 2048;
const DEMUCS_PAD_LEFT: usize = 1536;
const DEMUCS_PAD_RIGHT: usize = 1620;
const DEMUCS_PADDED_LEN: usize = DEMUCS_SEGMENT_LEN + DEMUCS_PAD_LEFT + DEMUCS_PAD_RIGHT;
const DEMUCS_CENTER_PAD: usize = DEMUCS_NFFT / 2;
const DEMUCS_FULL_LEN: usize = DEMUCS_PADDED_LEN + 2 * DEMUCS_CENTER_PAD;

fn periodic_hann_4096() -> Vec<f32> {
    (0..DEMUCS_NFFT)
        .map(|n| (0.5 - 0.5 * (2.0 * PI * (n as f64) / (DEMUCS_NFFT as f64)).cos()) as f32)
        .collect()
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (len as isize - 1) * 2;
    let mut r = idx.rem_euclid(period);
    if r >= len as isize {
        r = period - r;
    }
    r as usize
}

fn reflect_pad_1d(signal: &[f32], pad_left: usize, pad_right: usize) -> Vec<f32> {
    let n = signal.len();
    let total = n + pad_left + pad_right;
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let orig = i as isize - pad_left as isize;
        out.push(signal[reflect_index(orig, n)]);
    }
    out
}

/// Computes `HTDemucs._magnitude(HTDemucs._spec(mix))` for a stereo `343_980`-sample chunk.
pub fn htdemucs_spec(ch_l: &[f32], ch_r: &[f32]) -> Vec<f32> {
    debug_assert_eq!(ch_l.len(), DEMUCS_SEGMENT_LEN);
    debug_assert_eq!(ch_r.len(), DEMUCS_SEGMENT_LEN);

    let window = periodic_hann_4096();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(DEMUCS_NFFT);
    let inv_sqrt_nfft = 1.0f32 / (DEMUCS_NFFT as f32).sqrt();

    let plane = DEMUCS_FREQS * DEMUCS_FRAMES;
    let mut mag = vec![0.0f32; 4 * plane];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); DEMUCS_NFFT];

    for (ch_idx, channel) in [ch_l, ch_r].iter().enumerate() {
        let p1 = reflect_pad_1d(channel, DEMUCS_PAD_LEFT, DEMUCS_PAD_RIGHT);
        let p2 = reflect_pad_1d(&p1, DEMUCS_CENTER_PAD, DEMUCS_CENTER_PAD);
        debug_assert_eq!(p2.len(), DEMUCS_FULL_LEN);

        let re_plane_base = (ch_idx * 2) * plane;
        let im_plane_base = (ch_idx * 2 + 1) * plane;

        for t in 0..DEMUCS_FRAMES {
            let full_frame = t + 2;
            let start = full_frame * DEMUCS_HOP;
            for n in 0..DEMUCS_NFFT {
                buf[n] = Complex::new(p2[start + n] * window[n], 0.0);
            }
            fft.process(&mut buf);
            for f in 0..DEMUCS_FREQS {
                let c = buf[f];
                let off = f * DEMUCS_FRAMES + t;
                mag[re_plane_base + off] = c.re * inv_sqrt_nfft;
                mag[im_plane_base + off] = c.im * inv_sqrt_nfft;
            }
        }
    }
    mag
}

/// Computes `HTDemucs._ispec(HTDemucs._mask(None, vocal_spec), 343_980)` from `[1, 4, 2048, 336]`.
pub fn htdemucs_ispec(vocal_spec: &[f32]) -> [Vec<f32>; 2] {
    let plane = DEMUCS_FREQS * DEMUCS_FRAMES;
    debug_assert_eq!(vocal_spec.len(), 4 * plane);

    let window = periodic_hann_4096();
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(DEMUCS_NFFT);
    let scale = 1.0f32 / (DEMUCS_NFFT as f32).sqrt();

    let total_frames = DEMUCS_FRAMES + 4;
    let mut win_sq = vec![0.0f32; DEMUCS_FULL_LEN];
    for t_full in 0..total_frames {
        let start = t_full * DEMUCS_HOP;
        for n in 0..DEMUCS_NFFT {
            win_sq[start + n] += window[n] * window[n];
        }
    }

    let mut out_channels = [
        vec![0.0f32; DEMUCS_SEGMENT_LEN],
        vec![0.0f32; DEMUCS_SEGMENT_LEN],
    ];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); DEMUCS_NFFT];

    for ch_idx in 0..2 {
        let re_plane_base = (ch_idx * 2) * plane;
        let im_plane_base = (ch_idx * 2 + 1) * plane;
        let mut accum = vec![0.0f32; DEMUCS_FULL_LEN];

        for t in 0..DEMUCS_FRAMES {
            let re0 = vocal_spec[re_plane_base + t];
            let im0 = vocal_spec[im_plane_base + t];
            buf[0] = Complex::new(re0, im0);
            for f in 1..DEMUCS_FREQS {
                let off = f * DEMUCS_FRAMES + t;
                let re = vocal_spec[re_plane_base + off];
                let im = vocal_spec[im_plane_base + off];
                buf[f] = Complex::new(re, im);
                buf[DEMUCS_NFFT - f] = Complex::new(re, -im);
            }
            buf[DEMUCS_FREQS] = Complex::new(0.0, 0.0);

            ifft.process(&mut buf);
            let start = (t + 2) * DEMUCS_HOP;
            for n in 0..DEMUCS_NFFT {
                accum[start + n] += (buf[n].re * scale) * window[n];
            }
        }

        let trim_start = DEMUCS_CENTER_PAD + DEMUCS_PAD_LEFT;
        for i in 0..DEMUCS_SEGMENT_LEN {
            let pos = trim_start + i;
            let denom = win_sq[pos];
            out_channels[ch_idx][i] = if denom > 1e-8 { accum[pos] / denom } else { 0.0 };
        }
    }

    out_channels
}

fn run_single_segment_onnx(
    session: &mut Session,
    ch_l: &[f32],
    ch_r: &[f32],
) -> Result<[Vec<f32>; 2], String> {
    let mag = htdemucs_spec(ch_l, ch_r);
    let mut mix = Vec::with_capacity(2 * DEMUCS_SEGMENT_LEN);
    mix.extend_from_slice(ch_l);
    mix.extend_from_slice(ch_r);

    let mag_tensor = Tensor::from_array(([1usize, 4, DEMUCS_FREQS, DEMUCS_FRAMES], mag))
        .map_err(|e| format!("Lỗi tạo tensor mag Demucs: {e}"))?;
    let mix_tensor = Tensor::from_array(([1usize, 2, DEMUCS_SEGMENT_LEN], mix))
        .map_err(|e| format!("Lỗi tạo tensor mix Demucs: {e}"))?;

    let outputs = session
        .run(ort::inputs![mag_tensor, mix_tensor])
        .map_err(|e| format!("Lỗi chạy suy luận Demucs ONNX: {e}"))?;

    let (_, vocal_spec) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Lỗi đọc vocal_spec Demucs: {e}"))?;
    let (_, vocal_time) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Lỗi đọc vocal_time Demucs: {e}"))?;

    let mut wave = htdemucs_ispec(vocal_spec);
    if vocal_time.len() >= 2 * DEMUCS_SEGMENT_LEN {
        for i in 0..DEMUCS_SEGMENT_LEN {
            wave[0][i] += vocal_time[i];
            wave[1][i] += vocal_time[DEMUCS_SEGMENT_LEN + i];
        }
    }
    Ok(wave)
}

fn padded_slice_center(
    src_l: &[f32],
    src_r: &[f32],
    offset: usize,
    chunk_len: usize,
    target_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let delta = target_len.saturating_sub(chunk_len);
    let start = offset as isize - (delta / 2) as isize;
    let total = src_l.len() as isize;
    let mut out_l = vec![0.0f32; target_len];
    let mut out_r = vec![0.0f32; target_len];
    for i in 0..target_len {
        let pos = start + i as isize;
        if pos >= 0 && pos < total {
            out_l[i] = src_l[pos as usize];
            out_r[i] = src_r[pos as usize];
        }
    }
    (out_l, out_r)
}

fn apply_split_onnx(
    session: &mut Session,
    in_l: &[f32],
    in_r: &[f32],
    overlap: f64,
) -> Result<[Vec<f32>; 2], String> {
    let length = in_l.len();
    let mut out_l = vec![0.0f32; length];
    let mut out_r = vec![0.0f32; length];
    let mut sum_w = vec![0.0f32; length];

    let half = DEMUCS_SEGMENT_LEN / 2;
    let mut weight = Vec::with_capacity(DEMUCS_SEGMENT_LEN);
    let max_w = (DEMUCS_SEGMENT_LEN - half) as f32;
    for i in 1..=half {
        weight.push(i as f32 / max_w);
    }
    for i in (1..=(DEMUCS_SEGMENT_LEN - half)).rev() {
        weight.push(i as f32 / max_w);
    }

    let stride = (((1.0 - overlap) * DEMUCS_SEGMENT_LEN as f64) as usize).max(1);
    let mut offset = 0usize;
    while offset < length {
        let chunk_len = (length - offset).min(DEMUCS_SEGMENT_LEN);
        let (seg_l, seg_r) =
            padded_slice_center(in_l, in_r, offset, chunk_len, DEMUCS_SEGMENT_LEN);
        let seg_out = run_single_segment_onnx(session, &seg_l, &seg_r)?;
        let trim_left = (DEMUCS_SEGMENT_LEN - chunk_len) / 2;
        for i in 0..chunk_len {
            let w = weight[i];
            out_l[offset + i] += w * seg_out[0][trim_left + i];
            out_r[offset + i] += w * seg_out[1][trim_left + i];
            sum_w[offset + i] += w;
        }
        offset += stride;
    }

    for i in 0..length {
        let d = sum_w[i].max(1e-8);
        out_l[i] /= d;
        out_r[i] /= d;
    }
    Ok([out_l, out_r])
}

/// Synchronously isolates vocals from a short mono 44.1 kHz reference clip using
/// Native Rust Demucs (`models/preclean/demucs/htdemucs_ft_vocals.onnx`).
pub fn separate_short_mono_vocals_sync(
    home: &Path,
    wav_mono_44k: &[f32],
    want_cuda: bool,
) -> Result<Vec<f32>, String> {
    if wav_mono_44k.is_empty() {
        return Ok(Vec::new());
    }
    let model_path = verify_preclean_onnx(home, "demucs/htdemucs_ft_vocals.onnx")
        .or_else(|_| verify_preclean_onnx(home, "demucs/htdemucs_vocals.onnx"))?;
    let threads = cpu_threads();
    let use_cuda = want_cuda && has_cuda_onnx_provider(home);
    let (mut session, using_cuda) =
        build_ort_session_device(home, &model_path, use_cuda, threads)?;
    let [vl, vr] = match apply_split_onnx(&mut session, wav_mono_44k, wav_mono_44k, 0.25) {
        Ok(res) => res,
        Err(_) if using_cuda => {
            let (mut cpu_sess, _) = build_ort_session_device(home, &model_path, false, threads)?;
            apply_split_onnx(&mut cpu_sess, wav_mono_44k, wav_mono_44k, 0.25)?
        }
        Err(e) => return Err(e),
    };
    let n = vl.len().min(vr.len()).min(wav_mono_44k.len());
    let mut mono = Vec::with_capacity(n);
    for i in 0..n {
        mono.push(0.5 * (vl[i] + vr[i]));
    }
    Ok(mono)
}
