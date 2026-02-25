import sounddevice as sd

devices = sd.query_devices()
target = "CABLE Input"
found = False

for i, dev in enumerate(devices):
    if target.lower() in dev['name'].lower():
        print(f"FOUND: Index {i} - {dev['name']}")
        found = True

if not found:
    print("Could not find device with name containing 'CABLE Input'")
    print("All devices:")
    for i, dev in enumerate(devices):
        print(f"{i}: {dev['name']}")
