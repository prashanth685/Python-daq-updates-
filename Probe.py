"""Probe the device's MQTT payloads and print what layout they most likely have.

Usage (from the project folder):
    py probe_topics.py                # uses broker 192.168.1.231
    py probe_topics.py 192.168.1.231  # or pass the broker IP

It listens to sarayu/d1/# for a few seconds, then for every binary topic prints
the message size and how "smooth" the data looks for different channel counts.
Interleaved data only looks smooth when it is split into the correct number of channels.
Copy the whole output back to Claude.
"""
import sys
import time
import numpy as np
import paho.mqtt.client as mqtt

BROKER = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.231"
PORT = 1883
LISTEN_SECONDS = 6

stats = {}


def roughness(a, ch):
    """Mean |sample[i+1] - sample[i]| per channel, if `a` is split into `ch` interleaved channels."""
    n = (a.size // ch) * ch
    if n < ch * 4:
        return float("nan")
    m = a[:n].astype(np.float64).reshape(-1, ch)
    return float(np.abs(np.diff(m, axis=0)).mean())


def on_connect(client, userdata, flags, rc):
    print(f"connected (rc={rc}); listening on sarayu/d1/# for {LISTEN_SECONDS}s ...")
    client.subscribe("sarayu/d1/#")


def on_message(client, userdata, msg):
    s = stats.setdefault(msg.topic, {"n": 0, "sizes": {}, "first": None})
    s["n"] += 1
    s["sizes"][len(msg.payload)] = s["sizes"].get(len(msg.payload), 0) + 1
    if s["first"] is None:
        s["first"] = bytes(msg.payload)


try:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)  # paho-mqtt 2.x
except AttributeError:
    client = mqtt.Client()                                   # paho-mqtt 1.x
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, 30)
client.loop_start()
time.sleep(LISTEN_SECONDS)
client.loop_stop()
client.disconnect()

print()
if not stats:
    print("No messages received. Is the device publishing and the broker IP right?")
    sys.exit(0)

for topic in sorted(stats):
    s = stats[topic]
    first = s["first"]
    print("=" * 70)
    print(f"topic: {topic}")
    print(f"  messages in {LISTEN_SECONDS}s: {s['n']}   payload sizes (bytes: count): {s['sizes']}")
    if len(first) < 64 or len(first) % 2 != 0:
        print(f"  (small / text payload) first bytes: {first[:40]!r}")
        continue

    arr = np.frombuffer(first, dtype="<u2")
    N = arr.size
    print(f"  uint16 values per message: {N}")
    print(f"  first 12 values: {arr[:12].tolist()}")

    print("  smoothness if split into N interleaved channels (smaller = better):")
    rows = []
    for ch in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):
        if N % ch == 0:
            r = roughness(arr, ch)
            rows.append((ch, r))
            print(f"    {ch:>2} channels: {r:10.1f}")
        else:
            print(f"    {ch:>2} channels: (not divisible)")

    # two blocks in one message: first k values = 4-ch block, rest = 6-ch block
    cands = []
    for k in range(0, N + 1, 4):
        if (N - k) % 6 == 0 and k >= 16 and (N - k) >= 24:
            ra = roughness(arr[:k], 4)
            rb = roughness(arr[k:], 6)
            cands.append(((ra * k + rb * (N - k)) / N, k, ra, rb))
    cands.sort()
    if cands:
        print("  best '4-ch block then 6-ch block' split points (lower score = better):")
        for score, k, ra, rb in cands[:4]:
            print(f"    4-ch block = {k} values ({k // 4} samples/ch), "
                  f"6-ch block = {N - k} values ({(N - k) // 6} samples/ch), score {score:.1f}")
    cands2 = []
    for k in range(0, N + 1, 6):
        if (N - k) % 4 == 0 and k >= 24 and (N - k) >= 16:
            ra = roughness(arr[:k], 6)
            rb = roughness(arr[k:], 4)
            cands2.append(((ra * k + rb * (N - k)) / N, k, ra, rb))
    cands2.sort()
    if cands2:
        print("  best '6-ch block then 4-ch block' split points:")
        for score, k, ra, rb in cands2[:4]:
            print(f"    6-ch block = {k} values ({k // 6} samples/ch), "
                  f"4-ch block = {N - k} values ({(N - k) // 4} samples/ch), score {score:.1f}")

print("=" * 70)
print("Done. Paste everything above back to Claude.")