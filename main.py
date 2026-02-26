import os
import subprocess
import re
import wave
import time
import json
import webbrowser
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import ollama

# --- AUDIO DEVICE DISCOVERY ---
print("--- Available Audio Devices ---")
print(sd.query_devices())
print("-------------------------------\n")

# Configuration
WHISPER_MODEL_SIZE = "small"
OLLAMA_MODEL = "mistral:7b-instruct-q4_K_M"
PIPER_PATH = os.path.join(os.getcwd(), "piper", "piper.exe")
VOICE_MODEL = os.path.join(os.getcwd(), "piper", "en_US-amy-medium.onnx")
TEMP_INPUT_FILE = "input.wav"
TEMP_OUTPUT_FILE = "output.wav"

ENABLE_REPORTS = True  # Set to False to disable logs and HTML reports

CHANNELS = 1
RATE = 16000

def find_device_by_name(name_substring, is_input=True):
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if name_substring.lower() in dev['name'].lower():
            if is_input and dev['max_input_channels'] > 0:
                return i
            if not is_input and dev['max_output_channels'] > 0:
                return i
    return None

INPUT_DEVICE_ID = find_device_by_name("CABLE Output", is_input=True) or 1
OUTPUT_DEVICE_ID = 18  # kept as original — ffplay handles output, not sounddevice

print(f"--- Audio Routing ---")
print(f"Input Device:  {INPUT_DEVICE_ID} ({sd.query_devices(INPUT_DEVICE_ID)['name'] if INPUT_DEVICE_ID is not None else 'NOT FOUND'})")
print(f"Output via:    ffplay -> CABLE Input (VB-Audio Virtual Cable)")
print(f"---------------------\n")

SILENCE_THRESHOLD = 0.01
SILENCE_DURATION = 1.2
CHUNK_DURATION = 0.1

chat_history = []


# ============================================================
# AUDIO RECORDING
# ============================================================

def record_audio(filename):
    try:
        print(f"\n[Using Input Device ID: {INPUT_DEVICE_ID}]")
        device_info = sd.query_devices(INPUT_DEVICE_ID, 'input')
        print(f"[Listening to: {device_info['name']}] (Speak now)")
    except Exception as e:
        print(f"!!! Audio Device Error: {e}")
        return False

    frames = []
    recording_started = False
    silent_chunks = 0
    max_silent_chunks = int(SILENCE_DURATION / CHUNK_DURATION)

    def callback(indata, frames_count, time_info, status):
        nonlocal recording_started, silent_chunks, frames
        if status:
            print(f"\n[Status]: {status}")
        amplitude = np.linalg.norm(indata) / np.sqrt(len(indata))
        frames.append(indata.copy())
        meter_len = int(amplitude * 80)
        meter = "█" * min(meter_len, 40)
        print(f"\rMic Level: [{meter:<40}] {amplitude:.4f}", end="", flush=True)
        if amplitude > SILENCE_THRESHOLD:
            if not recording_started:
                print(f"\n[AI detected speech - recording...]")
            recording_started = True
            silent_chunks = 0
        elif recording_started:
            silent_chunks += 1
        else:
            if len(frames) > 20:
                frames.pop(0)

    try:
        with sd.InputStream(samplerate=RATE, channels=CHANNELS,
                            device=INPUT_DEVICE_ID, callback=callback,
                            blocksize=int(RATE * CHUNK_DURATION)):
            while not (recording_started and silent_chunks > max_silent_chunks):
                sd.sleep(100)
    except Exception as e:
        print(f"Error during streaming: {e}")
        return False

    print("[Finished recording]")
    audio_data = np.concatenate(frames, axis=0)
    audio_int16 = (audio_data * 32767).astype(np.int16)
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(audio_int16.tobytes())
    return True


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_audio(filename, model):
    print("[Transcribing...]")
    # language="en" skips auto-detection, faster and more accurate
    segments, info = model.transcribe(filename, beam_size=5, language="en")
    text = " ".join([segment.text for segment in segments]).strip()
    return text


# ============================================================
# PERSONA LOADER
# ============================================================

def load_persona():
    persona_dir = os.path.join(os.getcwd(), "personas")
    if not os.path.exists(persona_dir):
        return "Assistant", "You are a helpful, concise voice assistant."
    files = [f for f in os.listdir(persona_dir) if f.endswith('.txt')]
    if not files:
        return "Assistant", "You are a helpful, concise voice assistant."
    if len(files) == 1:
        selected_file = files[0]
        print(f"\nONLY ACTOR AVAILABLE: {selected_file.replace('.txt', '').capitalize()}")
    else:
        print("\nAVAILABLE ACTORS:")
        for i, filename in enumerate(files):
            print(f"[{i}] {filename.replace('.txt', '').capitalize()}")
        try:
            choice = int(input("\nWho should I be today? (Enter number): "))
            selected_file = files[choice]
        except (ValueError, IndexError):
            return "Assistant", "You are a helpful, concise voice assistant."
    with open(os.path.join(persona_dir, selected_file), 'r') as f:
        system_prompt = f.read().strip()
    return selected_file.replace('.txt', ''), system_prompt


# ============================================================
# REPORT GENERATION
# ============================================================

EVALUATION_PROMPT = """
You are an expert interview evaluator. Below is a transcript of a job interview between an AI recruiter and a candidate.
Analyze the candidate's responses carefully and return a JSON object with the following structure.
IMPORTANT: Return ONLY valid JSON, no extra text, no markdown backticks.

{
  "candidate_name": "inferred from conversation or Unknown",
  "overall_score": <integer 0-100>,
  "recommendation": "Strong Hire | Hire | Maybe | No Hire",
  "summary": "2-3 sentence overall assessment of the candidate",
  "scores": {
    "communication": <integer 0-100>,
    "technical_knowledge": <integer 0-100>,
    "confidence": <integer 0-100>,
    "problem_solving": <integer 0-100>,
    "cultural_fit": <integer 0-100>
  },
  "strengths": ["strength 1", "strength 2", "strength 3"],
  "improvements": ["area 1", "area 2", "area 3"],
  "notable_quotes": ["direct quote from candidate 1", "direct quote from candidate 2"],
  "interview_duration_estimate": "estimated in minutes based on message count"
}

INTERVIEW TRANSCRIPT:
"""

def evaluate_transcript(transcript_text):
    print("\n[Generating candidate evaluation via Ollama...]")
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{'role': 'user', 'content': EVALUATION_PROMPT + transcript_text}]
        )
        content = response['message']['content'].strip()
        content = re.sub(r'^```json\s*', '', content)
        content = re.sub(r'^```\s*', '', content)
        content = re.sub(r'\s*```$', '', content)
        return json.loads(content)
    except json.JSONDecodeError as e:
        print(f"[Warning] Could not parse evaluation JSON: {e}. Using fallback.")
        return None
    except Exception as e:
        print(f"[Warning] Evaluation failed: {e}. Using fallback.")
        return None

def generate_html_report(eval_data, transcript_text, timestamp):
    if eval_data is None:
        eval_data = {
            "candidate_name": "Unknown", "overall_score": 0,
            "recommendation": "Review Manually",
            "summary": "Automated evaluation could not be completed. Please review the transcript manually.",
            "scores": {"communication": 0, "technical_knowledge": 0, "confidence": 0, "problem_solving": 0, "cultural_fit": 0},
            "strengths": ["N/A"], "improvements": ["N/A"],
            "notable_quotes": [], "interview_duration_estimate": "Unknown"
        }

    scores = eval_data.get("scores", {})
    comm    = scores.get("communication", 0)
    tech    = scores.get("technical_knowledge", 0)
    conf    = scores.get("confidence", 0)
    prob    = scores.get("problem_solving", 0)
    cult    = scores.get("cultural_fit", 0)
    overall = eval_data.get("overall_score", 0)
    rec     = eval_data.get("recommendation", "N/A")
    candidate = eval_data.get("candidate_name", "Unknown")
    summary   = eval_data.get("summary", "")
    strengths = eval_data.get("strengths", [])
    improvements = eval_data.get("improvements", [])
    quotes   = eval_data.get("notable_quotes", [])
    duration = eval_data.get("interview_duration_estimate", "N/A")

    rec_colors = {
        "Strong Hire": "#00ff9d", "Hire": "#4ade80",
        "Maybe": "#facc15", "No Hire": "#f87171", "Review Manually": "#94a3b8"
    }
    rec_color = rec_colors.get(rec, "#94a3b8")

    def score_color(s):
        if s >= 75: return "#00ff9d"
        if s >= 50: return "#facc15"
        return "#f87171"

    strengths_html = "".join(f'<li>{s}</li>' for s in strengths)
    improvements_html = "".join(f'<li>{i}</li>' for i in improvements)
    quotes_html = "".join(f'<blockquote>"{q}"</blockquote>' for q in quotes) if quotes else "<p style='color:#475569'>No notable quotes captured.</p>"

    transcript_lines = []
    for line in transcript_text.strip().split('\n'):
        if line.startswith("USER:"):
            transcript_lines.append(f'<div class="t-line user"><span class="t-role">Candidate</span><span class="t-text">{line[5:].strip()}</span></div>')
        elif line.startswith("ASSISTANT:"):
            transcript_lines.append(f'<div class="t-line assistant"><span class="t-role">Aria</span><span class="t-text">{line[10:].strip()}</span></div>')
        elif line.strip():
            transcript_lines.append(f'<div class="t-line"><span class="t-text">{line.strip()}</span></div>')
    transcript_html = "\n".join(transcript_lines)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Interview Report - {candidate}</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet"/>
<style>
  :root {{ --bg: #080c14; --surface: #0d1220; --surface2: #131929; --border: #1e2d45; --accent: #00c8ff; --accent2: #7b61ff; --text: #e2e8f0; --muted: #64748b; --green: #00ff9d; --yellow: #facc15; --red: #f87171; }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Syne', sans-serif; min-height: 100vh; overflow-x: hidden; }}
  body::before {{ content: ''; position: fixed; inset: 0; background-image: linear-gradient(rgba(0,200,255,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(0,200,255,0.03) 1px, transparent 1px); background-size: 40px 40px; pointer-events: none; z-index: 0; }}
  .container {{ position: relative; z-index: 1; max-width: 1100px; margin: 0 auto; padding: 40px 24px 80px; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 48px; padding-bottom: 32px; border-bottom: 1px solid var(--border); animation: fadeDown 0.6s ease both; }}
  .header-left h1 {{ font-size: 2.2rem; font-weight: 800; background: linear-gradient(135deg, #00c8ff, #7b61ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1.1; }}
  .header-left .subtitle {{ color: var(--muted); font-family: 'Space Mono', monospace; font-size: 0.78rem; margin-top: 8px; letter-spacing: 0.05em; }}
  .rec-badge {{ padding: 10px 24px; border-radius: 4px; font-weight: 800; font-size: 0.9rem; letter-spacing: 0.1em; text-transform: uppercase; border: 2px solid {rec_color}; color: {rec_color}; box-shadow: 0 0 20px {rec_color}33; animation: pulse 2s infinite; }}
  @keyframes pulse {{ 0%, 100% {{ box-shadow: 0 0 20px {rec_color}33; }} 50% {{ box-shadow: 0 0 35px {rec_color}66; }} }}
  .overview-grid {{ display: grid; grid-template-columns: 200px 1fr; gap: 24px; margin-bottom: 32px; animation: fadeUp 0.6s 0.1s ease both; }}
  .score-ring-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 32px 16px; }}
  .ring-wrap {{ position: relative; width: 120px; height: 120px; margin-bottom: 12px; }}
  .ring-wrap svg {{ transform: rotate(-90deg); }}
  .ring-bg {{ fill: none; stroke: var(--border); stroke-width: 8; }}
  .ring-fill {{ fill: none; stroke: url(#ringGrad); stroke-width: 8; stroke-linecap: round; stroke-dasharray: 326; stroke-dashoffset: {int(326 * (1 - overall/100))}; }}
  .ring-label {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }}
  .ring-label .num {{ font-family: 'Space Mono', monospace; font-size: 1.8rem; font-weight: 700; color: var(--accent); }}
  .ring-label .out {{ font-size: 0.7rem; color: var(--muted); }}
  .score-ring-card .label {{ font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }}
  .summary-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 28px; display: flex; flex-direction: column; gap: 16px; }}
  .meta-row {{ display: flex; gap: 24px; flex-wrap: wrap; }}
  .meta-item {{ display: flex; flex-direction: column; gap: 4px; }}
  .meta-item .mk {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }}
  .meta-item .mv {{ font-family: 'Space Mono', monospace; font-size: 0.9rem; color: var(--text); }}
  .summary-text {{ color: #94a3b8; font-size: 0.95rem; line-height: 1.7; }}
  .scores-section {{ margin-bottom: 32px; animation: fadeUp 0.6s 0.2s ease both; }}
  .section-title {{ font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 16px; display: flex; align-items: center; gap: 8px; }}
  .section-title::after {{ content: ''; flex: 1; height: 1px; background: var(--border); }}
  .score-bars {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .score-bar-item {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; }}
  .bar-header {{ display: flex; justify-content: space-between; margin-bottom: 10px; }}
  .bar-name {{ font-size: 0.85rem; font-weight: 600; }}
  .bar-num {{ font-family: 'Space Mono', monospace; font-size: 0.85rem; }}
  .bar-track {{ height: 6px; background: var(--border); border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 32px; animation: fadeUp 0.6s 0.3s ease both; }}
  .list-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; }}
  .list-card h3 {{ font-size: 0.85rem; font-weight: 600; margin-bottom: 16px; display: flex; align-items: center; gap: 8px; }}
  .dot-green {{ width: 8px; height: 8px; border-radius: 50%; background: var(--green); display: inline-block; }}
  .dot-red {{ width: 8px; height: 8px; border-radius: 50%; background: var(--red); display: inline-block; }}
  .list-card ul {{ list-style: none; display: flex; flex-direction: column; gap: 10px; }}
  .list-card li {{ font-size: 0.875rem; color: #94a3b8; padding-left: 16px; position: relative; line-height: 1.5; }}
  .list-card li::before {{ content: '->'; position: absolute; left: 0; color: var(--accent); font-size: 0.75rem; }}
  .quotes-section {{ margin-bottom: 32px; animation: fadeUp 0.6s 0.4s ease both; }}
  .quotes-grid {{ display: flex; flex-direction: column; gap: 12px; }}
  blockquote {{ background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent2); border-radius: 0 10px 10px 0; padding: 16px 20px; font-style: italic; color: #94a3b8; font-size: 0.9rem; line-height: 1.6; }}
  .transcript-section {{ animation: fadeUp 0.6s 0.5s ease both; }}
  .transcript-box {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; max-height: 420px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }}
  .transcript-box::-webkit-scrollbar {{ width: 4px; }}
  .transcript-box::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 99px; }}
  .t-line {{ display: flex; flex-direction: column; gap: 4px; }}
  .t-role {{ font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase; font-family: 'Space Mono', monospace; }}
  .t-line.user .t-role {{ color: var(--accent); }}
  .t-line.assistant .t-role {{ color: var(--accent2); }}
  .t-text {{ font-size: 0.875rem; color: #94a3b8; line-height: 1.6; }}
  @keyframes fadeDown {{ from {{ opacity: 0; transform: translateY(-20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
  @keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
  @media (max-width: 700px) {{ .overview-grid, .score-bars, .two-col {{ grid-template-columns: 1fr; }} .header {{ flex-direction: column; gap: 16px; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="header-left"><h1>Interview Report</h1><div class="subtitle">SESSION · {timestamp} · ARIA AI RECRUITER</div></div>
    <div class="rec-badge">{rec}</div>
  </div>
  <div class="overview-grid">
    <div class="score-ring-card">
      <div class="ring-wrap">
        <svg width="120" height="120" viewBox="0 0 120 120">
          <defs><linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#00c8ff"/><stop offset="100%" stop-color="#7b61ff"/></linearGradient></defs>
          <circle class="ring-bg" cx="60" cy="60" r="52"/>
          <circle class="ring-fill" cx="60" cy="60" r="52"/>
        </svg>
        <div class="ring-label"><span class="num">{overall}</span><span class="out">/100</span></div>
      </div>
      <span class="label">Overall Score</span>
    </div>
    <div class="summary-card">
      <div class="meta-row">
        <div class="meta-item"><span class="mk">Candidate</span><span class="mv">{candidate}</span></div>
        <div class="meta-item"><span class="mk">Duration</span><span class="mv">{duration}</span></div>
        <div class="meta-item"><span class="mk">Date</span><span class="mv">{timestamp[:8]}</span></div>
      </div>
      <div class="summary-text">{summary}</div>
    </div>
  </div>
  <div class="scores-section">
    <div class="section-title">Skill Breakdown</div>
    <div class="score-bars">
      <div class="score-bar-item"><div class="bar-header"><span class="bar-name">Communication</span><span class="bar-num" style="color:{score_color(comm)}">{comm}</span></div><div class="bar-track"><div class="bar-fill" style="width:{comm}%;background:{score_color(comm)}"></div></div></div>
      <div class="score-bar-item"><div class="bar-header"><span class="bar-name">Technical Knowledge</span><span class="bar-num" style="color:{score_color(tech)}">{tech}</span></div><div class="bar-track"><div class="bar-fill" style="width:{tech}%;background:{score_color(tech)}"></div></div></div>
      <div class="score-bar-item"><div class="bar-header"><span class="bar-name">Confidence</span><span class="bar-num" style="color:{score_color(conf)}">{conf}</span></div><div class="bar-track"><div class="bar-fill" style="width:{conf}%;background:{score_color(conf)}"></div></div></div>
      <div class="score-bar-item"><div class="bar-header"><span class="bar-name">Problem Solving</span><span class="bar-num" style="color:{score_color(prob)}">{prob}</span></div><div class="bar-track"><div class="bar-fill" style="width:{prob}%;background:{score_color(prob)}"></div></div></div>
      <div class="score-bar-item" style="grid-column:1/-1"><div class="bar-header"><span class="bar-name">Cultural Fit</span><span class="bar-num" style="color:{score_color(cult)}">{cult}</span></div><div class="bar-track"><div class="bar-fill" style="width:{cult}%;background:{score_color(cult)}"></div></div></div>
    </div>
  </div>
  <div class="two-col">
    <div class="list-card"><h3><span class="dot-green"></span> Strengths</h3><ul>{strengths_html}</ul></div>
    <div class="list-card"><h3><span class="dot-red"></span> Areas to Improve</h3><ul>{improvements_html}</ul></div>
  </div>
  <div class="quotes-section"><div class="section-title">Notable Quotes</div><div class="quotes-grid">{quotes_html}</div></div>
  <div class="transcript-section"><div class="section-title">Full Transcript</div><div class="transcript-box">{transcript_html}</div></div>
</div>
</body>
</html>"""
    return html

def save_session():
    global chat_history
    if not chat_history:
        return
    if not ENABLE_REPORTS:
        print("[Reports disabled — set ENABLE_REPORTS = True to enable]")
        return
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    transcript_text = "".join(f"{msg['role'].upper()}: {msg['content']}\n" for msg in chat_history)
    log_path = os.path.join(log_dir, f"interview_{timestamp}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)
    print(f"[Log saved: {log_path}]")
    eval_data = evaluate_transcript(transcript_text)
    html_content = generate_html_report(eval_data, transcript_text, timestamp)
    report_path = os.path.join(log_dir, f"report_{timestamp}.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[Report saved: {report_path}]")
    webbrowser.open(f"file:///{os.path.abspath(report_path)}")
    print("[Report opened in browser]")


# ============================================================
# CLEAN RESPONSE — strips all LLM artifacts before speaking
# ============================================================

def clean_response(text):
    # FIX 1: Remove internal LLM tags like [INTRO], [PROJECT], [TECHNICAL]
    text = re.sub(r'\[.*?\]', '', text)
    # FIX 2: Remove code fences like ```yaml, ```json, ```
    text = re.sub(r'```[\w]*\n?', '', text)
    text = re.sub(r'```', '', text)
    # Remove markdown bold/italic
    text = re.sub(r'\*\*?(.*?)\*\*?', r'\1', text)
    # Remove markdown headers
    text = re.sub(r'#+\s*', '', text)
    # Remove bullet points and numbered lists
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s*', '', text, flags=re.MULTILINE)
    # Remove self-labeling like "Aria:", "Assistant:", "Recruiter:"
    text = re.sub(r'^(Aria|AI|Assistant|Recruiter)\s*:\s*', '', text, flags=re.IGNORECASE)
    # Collapse newlines into spaces
    text = re.sub(r'\n{2,}', ' ', text)
    text = re.sub(r'\n', ' ', text)
    # Remove extra spaces
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


# ============================================================
# LLM
# ============================================================

def get_llm_response(prompt, system_prompt):
    global chat_history
    print(f"[User]: {prompt}")
    chat_history.append({'role': 'user', 'content': prompt})
    try:
        # Increased from 6 to 14 for better memory (7 full exchanges)
        messages = [{'role': 'system', 'content': system_prompt}] + chat_history[-14:]
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "temperature": 0.75,
                "top_p": 0.9,
                "repeat_penalty": 1.2,
            }
        )
        content = response['message']['content']
        content = clean_response(content)
        chat_history.append({'role': 'assistant', 'content': content})
        return content
    except Exception as e:
        return "Sorry, I ran into a technical issue. Give me just a moment."


# ============================================================
# TTS + PLAYBACK — uses ffplay exactly like original working code
# ============================================================

def speak_text(text):
    # Clean before speaking to strip any remaining artifacts
    clean_text = clean_response(text)
    clean_text = clean_text.encode('ascii', 'ignore').decode('ascii')
    print(f"[Assistant]: {clean_text}")
    try:
        if os.path.exists(TEMP_OUTPUT_FILE):
            os.remove(TEMP_OUTPUT_FILE)

        # Generate speech with Piper TTS
        tts_proc = subprocess.Popen(
            [PIPER_PATH, "-m", VOICE_MODEL, "-f", TEMP_OUTPUT_FILE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        tts_proc.communicate(input=clean_text)

        if not os.path.exists(TEMP_OUTPUT_FILE):
            print("Error: Piper failed to generate output.wav")
            return

        print(f"[Playing via ffplay to CABLE Input...]")

        # Use ffplay with DirectSound — same as original working code
        env = os.environ.copy()
        env["SDL_AUDIODRIVER"] = "directsound"
        env["AUDIODEV"] = "CABLE Input (VB-Audio Virtual Cable)"

        subprocess.run(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
             "-af", "volume=2.0",
             TEMP_OUTPUT_FILE],
            env=env,
            capture_output=True
        )

        time.sleep(0.1)
        try:
            os.remove(TEMP_OUTPUT_FILE)
        except:
            pass

    except FileNotFoundError:
        print("Error: ffplay not found. Install ffmpeg and ensure it's in PATH.")
    except Exception as e:
        print(f"Error in TTS/Playback: {e}")

def sf_read_wav(filename):
    with wave.open(filename, 'rb') as wf:
        n_channels = wf.getnchannels()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        data = wf.readframes(n_frames)
        audio = np.frombuffer(data, dtype=np.int16)
        audio = audio.astype(np.float32) / 32767.0
        if n_channels > 1:
            audio = audio.reshape(-1, n_channels)
        return audio, framerate


# ============================================================
# MAIN
# ============================================================

def main():
    if not os.path.exists(PIPER_PATH):
        print(f"Error: piper.exe not found at {PIPER_PATH}")
        return
    if not os.path.exists(VOICE_MODEL):
        print(f"Error: Voice model not found at {VOICE_MODEL}")
        return

    print("Initializing Whisper Model...")
    try:
        whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")
        print("[Whisper loaded on GPU]")
    except Exception as e:
        print(f"[CUDA failed, falling back to CPU]: {e}")
        whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        print("[Whisper loaded on CPU]")

    role_name, system_prompt = load_persona()

    print("\n" + "="*30)
    print(f" System Online: I am now the {role_name}!")
    print("="*30)

    print("\n[AI is initiating the conversation...]")
    initial_greeting = get_llm_response(
        "The interview is starting now. Greet the candidate warmly, introduce yourself as Aria, and ask them to introduce themselves — not their resume, but who they are as a person.",
        system_prompt
    )
    speak_text(initial_greeting)

    try:
        while True:
            if not record_audio(TEMP_INPUT_FILE):
                time.sleep(1)
                continue

            text = transcribe_audio(TEMP_INPUT_FILE, whisper_model)

            if not text or len(text) < 2:
                print("No clear speech detected.")
                continue

            print(f"[Transcribed]: {text}")

            # FIX 4 + FIX 3: ALL trigger checks BEFORE LLM call
            if "next candidate" in text.lower() or "reset session" in text.lower():
                global chat_history
                save_session()
                chat_history = []
                print("\n[SYSTEM]: Memory cleared for next session.")
                # Hardcoded — no LLM call for system commands
                speak_text("Got it. Memory cleared, ready for the next candidate.")
                continue

            if "goodbye" in text.lower() or "exit" in text.lower():
                # Exit check BEFORE LLM call so no extra response fires
                save_session()
                speak_text("It was great talking to you today. Take care!")
                print("Goodbye!")
                break

            # Normal conversation
            response = get_llm_response(text, system_prompt)
            speak_text(response)

    except KeyboardInterrupt:
        print("\nExiting...")
        save_session()
    finally:
        if os.path.exists(TEMP_INPUT_FILE):
            try:
                os.remove(TEMP_INPUT_FILE)
            except:
                pass

if __name__ == "__main__":
    main()