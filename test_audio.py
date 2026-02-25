import sounddevice as sd
import numpy as np

# Generate a simple 1-second test tone
def make_tone(freq=440, duration=1, samplerate=44100):
    t = np.linspace(0, duration, int(samplerate * duration), False)
    return (np.sin(2 * np.pi * freq * t) * 0.3).astype(np.float32)

devices = sd.query_devices()

print("Testing all OUTPUT devices that contain 'CABLE'...\n")

for i, dev in enumerate(devices):
    if 'cable' in dev['name'].lower() and dev['max_output_channels'] > 0:
        for rate in [48000, 44100, 16000]:
            try:
                tone = make_tone(samplerate=rate)
                sd.play(tone, samplerate=rate, device=i)
                sd.wait()
                print(f"SUCCESS: Device {i} | {dev['name']} | {rate}Hz")
                break
            except Exception as e:
                print(f"FAIL:    Device {i} | {dev['name']} | {rate}Hz | {e}")














