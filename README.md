# 🎙️ Beat Claude — AI Voice Interviewer

A fully local, end-to-end AI voice agent that conducts technical and HR interviews over Google Meet (or any video call platform) using a Virtual Audio Cable. No paid APIs. Runs entirely on your machine.

---

## How It Works

```
Your Mic → [CABLE Output] → voice_chat.py
                              ↓
                        Faster-Whisper (STT on GPU)
                              ↓
                        Ollama / Mistral 7B (LLM)
                              ↓
                        Piper TTS (speech synthesis)
                              ↓
                         ffplay → [CABLE Input] → Google Meet
```

1. **Listens** to audio from `CABLE Output` (the virtual mic that captures your candidate's voice from Meet)
2. **Transcribes** speech using Faster-Whisper running on GPU (CUDA)
3. **Generates** a response using the Mistral 7B model via Ollama
4. **Speaks** the response via Piper TTS, routing audio back into `CABLE Input` (which Meet sees as your microphone)

---

## Requirements

### Software
| Tool | Purpose |
|---|---|
| Python 3.11 | Runtime |
| [Ollama](https://ollama.ai) | Local LLM server |
| [Piper TTS](https://github.com/rhasspy/piper) | Text-to-speech engine |
| [ffmpeg/ffplay](https://www.gyan.dev/ffmpeg/builds/) | Audio playback routing |
| [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) | Audio routing between app and Meet |
| CUDA Toolkit + PyTorch (CUDA build) | GPU-accelerated transcription |

### Python Packages
```bash
pip install faster-whisper sounddevice numpy ollama
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

### Ollama Model
```bash
ollama pull mistral:7b-instruct-q4_K_M
```

### Piper Voice Model
Place these files inside the `./piper/` directory:
- `piper.exe`
- `en_US-amy-medium.onnx`
- `en_US-amy-medium.onnx.json`

---

## Audio Routing Setup (Windows)

This is the most critical part. The app uses VB-Audio Virtual Cable to bridge audio between Python and video calls.

```
Google Meet                    Python Script
    ↓                               ↓
"Microphone" = CABLE Output    Listens on CABLE Output  ← (candidate's voice IN)
"Speaker"    = CABLE Input     Plays Aria's voice OUT  → (AI's voice OUT)
```

**In Google Meet settings:**
- Microphone → `CABLE Output (VB-Audio Virtual Cable)`
- Speaker → your real headphones/speakers (so you can hear yourself)

**In Windows Sound settings (optional, to hear the AI yourself):**
- Open VB-Audio CABLE properties → Listen to this device → your headphones

---

## Running the App

```bash
cd "ai voice"
python voice_chat.py
```

The app will:
1. List all audio devices and confirm routing
2. Load the Whisper model onto GPU
3. Auto-select the `Recruiter` (Aria) persona
4. **Aria speaks first** — introducing herself and kicking off the interview
5. Enter the listen → transcribe → respond loop

**To stop:** Press `Ctrl+C` in the terminal.

---

## Configuration

All key settings are at the top of `voice_chat.py`:

```python
WHISPER_MODEL_SIZE = "small"       # "tiny" | "base" | "small" | "medium"
OLLAMA_MODEL = "mistral:7b-instruct-q4_K_M"
ENABLE_REPORTS = False             # Set True to generate HTML interview reports
SILENCE_THRESHOLD = 0.01          # Sensitivity for speech detection
SILENCE_DURATION = 1.2            # Seconds of silence before recording stops
```

### Switching personas
Add or edit `.txt` files in the `./personas/` folder. Each file is a system prompt.  
If only one `.txt` file exists, it's auto-selected with no prompt.

### Enabling Interview Reports
Set `ENABLE_REPORTS = True` to enable:
- Transcript `.txt` saved to `./logs/`
- AI-generated HTML report (scores, strengths, notable quotes) auto-opened in browser
- Triggered automatically on `Ctrl+C`, "goodbye", or "next candidate" / "reset session"

---

## Special Voice Commands

| Say... | What happens |
|---|---|
| *"next candidate"* or *"reset session"* | Clears memory, generates report (if enabled), ready for next candidate |
| *"goodbye"* or *"exit"* | Ends session gracefully and generates report |
| `Ctrl+C` | Force-exits and generates report (if enabled) |

---

## GPU Memory Notes (RTX 3050 6GB)

| Component | VRAM Usage |
|---|---|
| Mistral 7B (Q4) via Ollama | ~4.5 GB |
| Whisper `small` | ~1.0 GB |
| Windows/Display overhead | ~0.5 GB |
| **Total** | **~6.0 GB** |

If you experience crashes, switch Whisper back to `"base"` (~500MB) to give Mistral more headroom.

---

## Project Structure

```
ai voice/
├── voice_chat.py          # Main application
├── personas/
│   └── recruiter.txt      # Aria — Senior Technical Recruiter persona
├── piper/
│   ├── piper.exe
│   ├── en_US-amy-medium.onnx
│   └── en_US-amy-medium.onnx.json
├── logs/                  # Generated interview transcripts & HTML reports
├── list_audio_devices.py  # Utility: list all audio input devices
├── check_devices.py       # Utility: verify audio device IDs
└── devices.txt            # Saved device list for reference
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `PaErrorCode -9985` or `-9996` | Google Meet is holding CABLE Input in exclusive mode. The app uses `ffplay` + DirectSound to bypass this — ensure ffmpeg is installed and in PATH. |
| AI not speaking in Meet | In Meet settings, set Microphone to `CABLE Output (VB-Audio Virtual Cable)` |
| Whisper model downloads on first run | Normal — it downloads once (~500MB for `small`) and caches locally. |
| Ollama `Error: accepts 1 arg(s)` | To kill Ollama: `Stop-Process -Name "ollama" -Force` |
| Low mic level (Mic Level stays at 0) | CABLE Output not getting any audio — check that Meet is routing audio to CABLE Input |
