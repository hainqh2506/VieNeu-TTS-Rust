# VieNeu-TTS-Rust

**VieNeu-TTS v3 Turbo thuần Rust — Không Python, không PyTorch.**
Thư viện Rust (`vieneu-tts`), CLI dòng lệnh (`vieneu`) và **HTTP API chuẩn OpenAI** (`vieneu serve`) cho tổng hợp tiếng nói tiếng Việt 48 kHz & nhân bản giọng nói Zero-Shot Voice Cloning chạy trực tiếp trên **ONNX Runtime (CUDA GPU & CPU)** kèm trình tải model trực tiếp từ **HuggingFace**.

---

## 1. So sánh hiệu năng & kiến trúc với Python `vieneu` gốc

Đo thực tế trên cùng cấu hình: **Intel Core Gen 13 (6 luồng) + NVIDIA GeForce RTX 3060 12 GB**, Windows 11 x64, cùng checkpoint **`blaze-voice-ai/vienue-v3-turbo-enhanced`**, giọng **Hải Đăng**, tần số lấy mẫu **48 kHz mono**, câu mẫu tiếng Việt dài **~4.8 giây**:

| Tiêu chí | **VieNeu-TTS-Rust (ONNX CUDA)** | **VieNeu-TTS-Rust (ONNX CPU)** | Python `vieneu 3.8.3` (PyTorch CUDA) | Python `vieneu 3.8.3` (ONNX CPU) |
| :--- | :---: | :---: | :---: | :---: |
| **Thời gian import + nạp model (Cold Start)** | **2.43 s** (`0 ms` import) | **2.35 s** (`0 ms` import) | 7.20 s (`1.19 s` import + `6.01 s` load) | 4.66 s (`1.20 s` import + `3.46 s` load) |
| **Độ trễ âm thanh đầu tiên — Streaming (`TTFA`)** | **154 ms** (**3.9× nhanh hơn**) | **180 ms** (**2.15× nhanh hơn**) | 607 ms | 387 ms |
| **Tổng thời gian Streaming (~4.8s audio)** | **1.58 s** (`RTF = 0.329`) | **1.69 s** (`RTF = 0.346`) | 3.33 s (`RTF = 0.681`) | 3.24 s (`RTF = 0.687`) |
| **Tổng hợp Batch (~4.8s audio)** | 1.40 s (`RTF = 0.292`, ONNX FP32) | **1.64 s** (`RTF = 0.336`, **1.72×**) | **0.53 s** (`RTF = 0.108`, PyTorch BF16)* | 2.83 s (`RTF = 0.599`) |
| **Hỗ trợ ONNX trên GPU CUDA** | **Có sẵn (`CUDAExecutionProvider`)** | Fallback tự động | Không (ép dùng PyTorch + `.safetensors`) | Chỉ CPU |
| **RAM tiến trình (Working Set)** | **~1.04 GB** | **~1.46 GB** | ~2.4–3.2 GB (Python + PyTorch CUDA) | ~1.6–1.9 GB |
| **Dung lượng bộ chạy (không tính model)** | **~10 MB** binary + ORT runtime | **~10 MB** binary + ~20 MB ORT CPU | ~5.5 GB (`Python` + `PyTorch CUDA` venv) | ~350–500 MB (`Python` + wheels) |
| **Phụ thuộc Python / GIL / venv** | **Không (100% Native Binary)** | **Không (100% Native Binary)** | Có (Python 3.10–3.12 + pip/uv + GIL) | Có |
| **HTTP API chuẩn OpenAI & Streaming** | **Tích hợp sẵn (`vieneu serve`)** | **Tích hợp sẵn (`vieneu serve`)** | Cần dựng thêm FastAPI/Uvicorn | Cần dựng thêm FastAPI/Uvicorn |
| **Tải model HuggingFace không cần Python** | **Tích hợp sẵn (`vieneu download`)** | **Tích hợp sẵn (`vieneu download`)** | Cần `huggingface_hub` Python | Cần `huggingface_hub` Python |

> **\*Ghi chú khách quan về Batch GPU:** Ở chế độ tổng hợp Batch không stream trên GPU, bản Python PyTorch khai thác được nhân Tensor Cores `BF16` nên đạt `0.53 s` (`RTF 0.108`) so với `1.40 s` (`RTF 0.292`) của đồ thị ONNX `FP32` hiện tại. Đổi lại, **VieNeu-TTS-Rust** vượt trội mạnh ở **tốc độ khởi động lạnh (nhanh hơn 3.0×)**, **Streaming độ trễ siêu thấp (`TTFA 154 ms` vs `607 ms` — nhanh hơn 3.9×)**, **tốc độ Streaming tổng thể (nhanh hơn 2.1×)**, **hiệu năng ONNX CPU (nhanh hơn 1.72×–2.15×)**, không cần cài Python/PyTorch ~5.5 GB và triển khai đơn giản bằng 1 tệp thực thi duy nhất.

---

## 2. Tính năng nổi bật

- **100% Pure Rust + ONNX Runtime (`ort` v2, API 31):** Hỗ trợ Windows, Linux và macOS (có GitHub Actions build sẵn cho cả 3 nền tảng).
- **Tự tải trọn bộ từ HuggingFace & GitHub (`vieneu download`):** Không cần `pip` hay `huggingface-cli` — tự động tải checkpoint `Enhanced` (`blaze-voice-ai/vienue-v3-turbo-enhanced`), `Base` (`pnnbao-ump/VieNeu-TTS-v3-Turbo`), codec `MOSS-Audio-Tokenizer-Nano-ONNX`, từ điển `sea_g2p.bin` và thư viện `ONNX Runtime v1.31.1` (CPU / CUDA 12 / CUDA 13). Hỗ trợ `HF_TOKEN` và `HF_ENDPOINT` (mirror).
- **G2P & Chuẩn hoá tiếng Việt thuần Rust (`crates/sea-g2p`):** Chuẩn hoá số, tiền tệ, ngày giờ, viết tắt song ngữ Việt–Anh và cảm xúc nội tuyến (`[cười]`, `[thở dài]`, `[hắng giọng]`).
- **HTTP API chuẩn OpenAI (`vieneu serve`):** Tương thích trực tiếp với OpenAI TTS SDK (`/v1/audio/speech`), hỗ trợ streaming WAV/PCM độ trễ ~154 ms, đăng ký & tái sử dụng giọng clone (`/v1/voices/clone`), clone 1 lần (`/v1/audio/clone`) và Bearer Auth.
- **Zero-Shot Voice Cloning chất lượng cao:** Cắt khoảng lặng 2 đầu (`top_db = 30`), phát hiện & tách nhạc nền tham chiếu tự động (AudioSet + HTDemucs ONNX nếu có), **Adaptive Denoise Gate** bảo vệ formant giọng gốc, **Best-of-4 SECS** reranking và lưu/nạp hồ sơ giọng `VoiceProfile` (`.json`).

---

## 3. Cài đặt & Chạy nhanh (từ GitHub Clone hoặc Release)

### Cách A: Tải bản dựng sẵn từ GitHub Releases
1. Tải gói `vieneu-<os>-<arch>.zip` (hoặc `.tar.gz`) từ mục **Releases** và giải nén (đã kèm sẵn `onnxruntime` CPU và 25 giọng mẫu `assets/voices_v3_turbo.json`).
2. Tải bộ model từ HuggingFace bằng 1 lệnh duy nhất:
   ```bash
   # Tải model Enhanced + Codec MOSS + sea_g2p.bin (dùng ORT sẵn có trong gói)
   ./vieneu download --model enhanced --ort auto

   # Nếu có GPU NVIDIA (CUDA 12 hoặc CUDA 13), tải thêm ONNX Runtime CUDA provider:
   ./vieneu download --model enhanced --ort cuda12
   # hoặc:
   ./vieneu download --model enhanced --ort cuda13
   ```

### Cách B: Build trực tiếp từ mã nguồn
Yêu cầu: Rust `1.85+` (Edition 2024).

```bash
git clone https://github.com/vuisme/VieNeu-TTS-Rust.git
cd VieNeu-TTS-Rust
cargo build --release --bin vieneu

# Tải ONNX Runtime + model Enhanced + MOSS codec + sea_g2p.bin từ HuggingFace
./target/release/vieneu download --model enhanced --ort auto

# Kiểm tra hệ thống (GPU CUDA, model, số giọng)
./target/release/vieneu info
```

> **Tuỳ chọn HuggingFace nâng cao:**
> - Dùng mirror: `HF_ENDPOINT=https://hf-mirror.com ./vieneu download` (hoặc `--hf-endpoint ...`)
> - Repo riêng tư / cần token: `HF_TOKEN=hf_xxx ./vieneu download` (hoặc `--hf-token ...`)
> - Tải cả 2 bản Enhanced & Base: `./vieneu download --model all`
> - Tải checkpoint VieNeu ONNX bất kỳ trên HuggingFace: `./vieneu download --hf-repo <owner/repo> --hf-rev main`
> - Tự động tải ở lần chạy đầu tiên: thêm cờ `--auto-download` vào `speak`, `stream`, `clone` hoặc `serve`.

---

## 4. Hướng dẫn sử dụng HTTP API (`vieneu serve`)

Khởi chạy server (mặc định lắng nghe `127.0.0.1:8080`, dùng GPU CUDA nếu có):

```bash
./vieneu serve --host 127.0.0.1 --port 8080
# Tuỳ chọn bảo vệ bằng API key và tự tải model nếu thiếu:
./vieneu serve --host 0.0.0.0 --port 8080 --api-key "sk-my-secret" --auto-download
```

### Bảng Endpoints

| Method & Route | Mô tả |
| :--- | :--- |
| `GET /health` | Trạng thái server, model đang nạp, backend (`CUDA`/`CPU`), `sample_rate` (`48000`) |
| `GET /v1/models` | Danh sách model chuẩn OpenAI (`vienue-v3-turbo-enhanced`, `vieneu-tts-v3-turbo`, `tts-1`, `tts-1-hd`) |
| `GET /v1/voices` | Danh sách 25 giọng có sẵn, ánh xạ bí danh OpenAI (`alloy`, `nova`...) và giọng clone đã lưu |
| `POST /v1/audio/speech` | Tổng hợp giọng nói chuẩn OpenAI (`wav`, `pcm`, `mp3`/`opus`/`flac` nếu có FFmpeg; hỗ trợ `"stream": true`) |
| `POST /v1/voices/clone` | Đăng ký tệp giọng mẫu (`multipart/form-data` hoặc JSON `audio_base64`) → lưu vào `voices/<id>.json` |
| `DELETE /v1/voices/{id}` | Xoá hồ sơ giọng clone đã lưu |
| `POST /v1/audio/clone` | Nhân bản giọng + đọc văn bản ngay trong 1 request, trả audio kèm header `X-SECS` |
| `POST /v1/g2p` | Chuẩn hoá văn bản, tách câu, phiên âm IPA và trả danh sách `token_ids` |

### Ví dụ gọi bằng `curl`

```bash
# 1. Đọc văn bản ra tệp WAV 48 kHz
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"vienue-v3-turbo-enhanced","voice":"Hải Đăng","input":"Xin chào từ VieNeu Rust HTTP API!","response_format":"wav"}' \
  --output speech.wav

# 2. Streaming WAV độ trễ thấp (~154 ms TTFA)
curl -N -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"voice":"Hải Đăng","input":"Phát trực tiếp từng đoạn âm thanh cực nhanh.","response_format":"wav","stream":true}' \
  --output stream.wav

# 3. Đăng ký giọng clone từ tệp mẫu 3.5-5s (multipart)
curl -X POST http://127.0.0.1:8080/v1/voices/clone \
  -F "name=GiongCuaToi" \
  -F "id=my_voice" \
  -F "audio=@sample.wav"

# 4. Đọc văn bản bằng giọng clone vừa đăng ký
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"voice":"my_voice","input":"Đây là câu nói dùng hồ sơ giọng đã nhân bản.","response_format":"wav"}' \
  --output cloned.wav
```

### Dùng trực tiếp với OpenAI SDK (Python / Node.js)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="tts-1-hd",
    voice="Hải Đăng",  # hoặc bí danh OpenAI "alloy" / id giọng clone "my_voice"
    input="Xin chào, đây là giọng tiếng Việt gọi qua OpenAI SDK!",
    response_format="wav",
) as resp:
    resp.stream_to_file("hello.wav")
```

---

## 5. Hướng dẫn sử dụng CLI & Thư viện Rust

### Các lệnh CLI

```powershell
# Kiểm tra GPU CUDA, ONNX Runtime & trạng thái model
./vieneu info

# Liệt kê 25 giọng tiếng Việt dựng sẵn
./vieneu voices

# Kiểm tra chuẩn hoá văn bản, phiên âm IPA & token IDs
./vieneu g2p "Giá SP500 hôm nay là 4.200,5 điểm. [cười] Tuyệt vời!"

# Đọc văn bản ra WAV (mặc định model Enhanced trên GPU CUDA)
./vieneu speak -v "Hải Đăng" -t "Xin chào từ VieNeu Rust!" -o out.wav

# Nhân bản giọng từ tệp mẫu (.wav/.mp3/.m4a), lưu hồ sơ .json và chấm điểm SECS
./vieneu clone --ref sample.wav --save-voice my.json --name "MyVoice" -t "Thử giọng nhân bản." -o cloned.wav

# Streaming độ trễ thấp từ hồ sơ giọng đã lưu (hoặc thêm --raw-stdout để pipe PCM16)
./vieneu stream --voice-file my.json -t "Đoạn phát trực tiếp." -o stream.wav

# Chạy daemon JSON-lines giữ nóng model trên VRAM
./vieneu worker --model enhanced
```

### Nhúng crate `vieneu-tts` vào dự án Rust khác

```toml
[dependencies]
vieneu-tts = { path = "crates/vieneu-tts" }
rand = "0.8"
```

```rust
use rand::{SeedableRng, rngs::StdRng};
use std::path::Path;
use vieneu_tts::{
    ModelVariant, SynthParams, VOICE_SAMPLE_RATE, VieNeuEngine,
    resolve_home, write_wav_pcm16_mono,
};

fn main() -> Result<(), String> {
    let home = resolve_home(None);
    let mut engine = VieNeuEngine::load_variant(&home, &ModelVariant::Enhanced, 0, true)?;
    let voice = engine.resolve_preset_voice(Some("Hải Đăng")).unwrap().clone();
    let mut rng = StdRng::seed_from_u64(42);

    let wav = engine.infer_text(
        "Xin chào từ thư viện VieNeu Rust độc lập!",
        &voice.speaker_emb,
        voice.codes.as_deref(),
        &SynthParams::default(),
        false,
        &mut rng,
    )?;
    write_wav_pcm16_mono(Path::new("hello.wav"), &wav, VOICE_SAMPLE_RATE)?;
    Ok(())
}
```

---

## 6. Cấu trúc Workspace

```text
VieNeu-TTS-Rust/
├── .github/workflows/
│   ├── ci.yml                     # CI đa nền tảng (Windows / Linux / macOS)
│   └── release.yml                # Tự đóng gói & phát hành GitHub Releases khi gắn tag v*
├── assets/
│   └── voices_v3_turbo.json       # 25 giọng đọc tiếng Việt dựng sẵn (Apache-2.0)
├── crates/
│   ├── sea-g2p/                   # Chuẩn hoá văn bản & G2P tiếng Việt thuần Rust
│   ├── vieneu-tts/                # Thư viện suy luận, Voice Cloning & trình tải HuggingFace/ORT
│   └── vieneu-cli/                # Binary CLI (`vieneu`) + HTTP API Server (`vieneu serve`)
├── Cargo.toml
├── LICENSE                        # Apache License 2.0
└── README.md
```

---

## 7. Ghi công & Giấy phép

- Dự án phát hành theo giấy phép **Apache License 2.0** (xem [LICENSE](LICENSE)).
- Trọng số mô hình & thành phần nguồn mở thượng nguồn:
  - [`pnnbao97/VieNeu-TTS`](https://github.com/pnnbao97/VieNeu-TTS) & [`pnnbao-ump/VieNeu-TTS-v3-Turbo`](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) (Apache-2.0)
  - [`blaze-voice-ai/vienue-v3-turbo-enhanced`](https://huggingface.co/blaze-voice-ai/vienue-v3-turbo-enhanced)
  - [`pnnbao97/sea-g2p`](https://github.com/pnnbao97/sea-g2p) (Apache-2.0)
  - [`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX)
  - [`microsoft/onnxruntime`](https://github.com/microsoft/onnxruntime)
