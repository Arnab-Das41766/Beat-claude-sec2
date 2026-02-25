import pyaudio

def list_devices():
    p = pyaudio.PyAudio()
    print("\nAvailable Audio Input Devices:")
    print("-" * 30)
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info.get('maxInputChannels') > 0:
            print(f"Index {i}: {info.get('name')}")
    p.terminate()

if __name__ == "__main__":
    list_devices()
