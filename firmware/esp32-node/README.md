# SKYWATCH ESP32 acoustic node

A ~10 € sensor node: an ESP32 dev board and an INMP441 I2S MEMS microphone. It runs the same
detector as the phone node page and sends the same signed summary: peak time, position, duration,
SNR and eight octave-band levels. **Raw audio never leaves the device.** No camera, no recording.

## Parts

| part | notes |
|---|---|
| ESP32 dev board (ESP32-WROOM-32, "esp32dev") | any board with free GPIO 25, 26, 33 |
| INMP441 I2S microphone breakout | omnidirectional, 24-bit, ~61 dB SNR |
| 5 V USB supply | 0.5 A is plenty |
| Weatherproof box with a mesh-covered hole and foam windscreen | wind noise is the main enemy outdoors |

## Wiring

| INMP441 | ESP32 |
|---|---|
| VDD | 3V3 |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 26 |
| WS | GPIO 25 |
| SD | GPIO 33 |

Keep the I2S wires short (under 15 cm). Change the pins in `include/config.h` if your board needs it.

## Configure

```bash
cd firmware/esp32-node
cp include/config.example.h include/config.h     # git-ignored: holds your Wi-Fi and node key
```

Edit `config.h`: Wi-Fi, the server URL, `NODE_ID`, `NODE_KEY`, and the node's fixed
position. The server makes the key: `skywatch nodes add esp32-1 --lat <lat> --lon <lon>`. To change it
later, run `skywatch nodes rotate esp32-1` and flash the new key within the grace period (24 h). Unsigned events are refused unless the server sets
`SKYWATCH_ALLOW_UNSIGNED=1`.

## Build and flash

With [PlatformIO](https://platformio.org/) (`pipx install platformio`):

```bash
pio run -t upload            # build and flash over USB
pio device monitor           # serial log at 115200 baud
```

Expected log: `time sync: offset ... rtt ... ms`, `SKYWATCH node esp32-1 listening`, then one line per
event with the server's answer (`HTTP 200 {"accepted":true,...}`).

## How it works

* 16 kHz I2S, 0.25 s frames; frame level in dBFS.
* Noise floor: median of the last 60 s. An event is ≥ 6 dB above the floor for ≥ 3 s.
* At the loudest frame: Hann window, 1024-point FFT, energy in 8 octave bands (20 Hz to 8 kHz);
  the server turns these into class probabilities (`perception/audio_classifier.classify_bands`).
* Time: offset to the SKYWATCH server clock from the fastest of seven `/api/time` probes, re-synced
  every 10 minutes (expect 5 to 50 ms on Wi-Fi). NTP is the fallback. This is enough for matching
  aircraft; TDOA localisation needs GPS-PPS timing (see the roadmap).
* Signing: HMAC-SHA256 with the node key over the canonical JSON. `include/payload.h` builds that JSON
  by hand; `tests/test_firmware_payload.py` compiles it on the host and checks it is byte-identical to the
  server's canonical form, so signatures cannot drift.
* Replay protection: a random nonce per event and a sequence number that starts from the clock at boot,
  so it keeps increasing across reboots.

## Privacy and placement

The node hears whatever is around it. It sends levels, never audio, but place it where it points at the
sky, not at a neighbour's garden, and tell people who live nearby what it is. Mounting it high and away
from roads and air conditioners cuts false events more than any software setting.

## Limitations

* No on-device classification: the server classifies from band levels (heuristic, see limitations.md).
* No Doppler ratio yet (needs a short audio buffer around the peak; planned).
* Not tested on every board revision. Report what works on yours.
