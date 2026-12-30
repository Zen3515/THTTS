# THTTS

THTTS is a local Thai and English text-to-speech Wyoming service for Home Assistant. One
process loads one selected backend and serves it on TCP port `10200` by default.

| Backend ID | Model/profile | Notes |
| --- | --- | --- |
| `vits` | VIZINTZOR Thai VITS | Choose female/male with `THTTS_VITS_MODEL`. |
| `f5-v1` | VIZINTZOR F5-TTS Thai v1 | Recommended current F5 profile. |
| `f5-v2` | VIZINTZOR F5-TTS Thai v2 | Uses Thai and English phonemes. |

Run separate THTTS instances on separate ports when Home Assistant needs more
than one backend. This is intentionally not a per-request model router.

Model weights are provided by [VIZINTZOR](https://huggingface.co/VIZINTZOR):
[VITS female](https://huggingface.co/VIZINTZOR/MMS-TTS-THAI-FEMALEV2),
[VITS male](https://huggingface.co/VIZINTZOR/MMS-TTS-THAI-MALEV2),
[F5 v1](https://huggingface.co/VIZINTZOR/F5-TTS-THAI), and
[F5 v2](https://huggingface.co/VIZINTZOR/F5-TTS-TH-V2). Review each model's
license before use or redistribution.

## Thai and English speech

Use `THTTS_BACKEND=f5-v1` for full English replies. Built-in voices advertise
`th`, `th-TH`, `en`, and `en-US`. A custom voice list controls its own advertised
languages. You can combine languages in one request, for example
`เปิดไฟในห้องนั่งเล่นผ่าน Home Assistant ตอนนี้เลยครับ`.

- F5 v1 reads English text directly. English and mixed passages use syllable
  counts to estimate speech duration against a Thai reference.
- F5 v2 converts each Thai or English span to phonemes in order. English
  pronunciation can vary with the reference voice.
- The Thai VITS models approximate English sounds in Thai script. This works
  best for occasional names. Full sentences can be difficult to understand.
  VITS tokenizers that support Latin letters retain their original input.

Common uppercase states such as `ON`, `OFF` and `OPEN` are spoken as words.
Initialisms such as `TV` and `USB` keep their capital letters.

Both container images include eSpeak. For local F5 v2 and Thai VITS, install
the eSpeak or eSpeak NG shared library for English pronunciation. Without
it, the service falls back to Thai letter names.

### Numbers and measurements

Both F5 profiles and the built-in Thai VITS voices read numbers and common
sensor units in Thai, including in mixed-language messages. Examples follow.

| Input | Spoken form |
| --- | --- |
| `1,234.05` | หนึ่งพันสองร้อยสามสิบสี่จุด ศูนย์ ห้า |
| `12/34` | สิบสอง ทับ สามสิบสี่ |
| `-2.5 °C` | ลบ สองจุด ห้า องศาเซลเซียส |
| `20–31℃` | ยี่สิบ ถึง สามสิบเอ็ด องศาเซลเซียส |
| `≥65%` | มากกว่าหรือเท่ากับ หกสิบห้า เปอร์เซ็นต์ |
| `07:05 น.` | เจ็ด นาฬิกา ห้า นาที |
| `5 ม.ค.` | ห้า มกราคม |
| `฿1,000` | หนึ่งพัน บาท |
| `16 µg/m³` | สิบหก ไมโครกรัมต่อลูกบาศก์เมตร |
| `12 km/h` | สิบสอง กิโลเมตรต่อชั่วโมง |
| `60 กม./ชม.` | หกสิบ กิโลเมตรต่อชั่วโมง |
| `08:00–09:30 น.` | แปด นาฬิกา ถึง เก้า นาฬิกา สามสิบ นาที |
| `฿100-฿200` | หนึ่งร้อย บาท ถึง สองร้อย บาท |
| `7-3=4` | เจ็ด ลบ สาม เท่ากับ สี่ |
| `2.5 kWh` | สองจุด ห้า กิโลวัตต์ชั่วโมง |

- A comma groups three digits. A dot introduces decimal digits, including
  trailing zeros. The service accepts Thai and full-width digits too.
- Leading zeros and ungrouped integers longer than seven digits are read
  digit by digit for phone numbers and codes. Use commas for large quantities.
- A slash reads as ทับ, including in dates. Recognized rates use ต่อ.
  ISO dates such as `2026-12-31` use the Thai month name.
- A bare `°` means องศา. Use `°C` or `℃` for Celsius and `°F` or `℉` for
  Fahrenheit. Unit capitalization matters, especially `mW` and `MW`.
- A hyphen between numbers indicates a range. In numeric equations with
  `=` it indicates subtraction. Use `−` for subtraction outside equations.
- Valid `HH:MM` values are times. A dotted time needs the Thai suffix,
  as in `14.30 น.` or `08.00–09.30 น.`.

## Run

```bash
uv sync
THTTS_BACKEND=f5-v1 THTTS_DEVICE=auto thtts
```

The selected model is loaded before the listener opens. Query its Wyoming
discovery response with:

```bash
thtts-healthcheck --host 127.0.0.1 --port 10200
```

### When speech starts

With `synthesize-start`/`synthesize-chunk`/`synthesize-stop`, THTTS can send
audio while the client is still sending text. An unambiguous sentence ending
starts synthesis immediately. A clause break such as a comma can start a
longer reply early. THTTS also recognizes Thai endings such as `ครับ` and
`ค่ะ` as soon as a separating space arrives, even if the next word has
yet to arrive. Without a space it waits for a 220 ms pause, so `ครับ` can
still become `ครับผม`. A pause inside a word or a decimal such as `28.`
leaves it buffered for more text.

Both streamed and one-shot `synthesize` requests send audio as each segment
finishes. Each model generates a whole segment before sending its first
packet. There is no artificial leading silence, and all segments share one
`audio-start`/`audio-stop` pair when audio is generated.

Home Assistant may buffer text before sending it, and some one-shot clients
wait for `audio-stop` before playing. To check the server's part of the delay,
set `THTTS_LOG_LEVEL=DEBUG`. The `First audio` log measures the time from the
first text to synthesis and to the first audio packet. `input_done=False`
means THTTS sent audio before receiving `synthesize-stop`.

The service buffers up to four pending segments per stream. If text arrives
faster than the model can speak, it waits for space and keeps the segments in
order. This limit is separate from the backend queue for competing requests.
At the target length the splitter prefers phrase breaks before words such
as `และ` or `and`. It keeps numbered list markers with their items and
recognizes common abbreviations such as `ดร.`, `Dr.` and `p.m.`.
Numbers and units stay together across incoming chunks up to the configured
maximum segment length. An idle flush releases complete phrases
at whitespace and holds unfinished readings for more text or the final stop.
If a Thai repetition mark `ๆ` arrives after a phrase was sent during a
pause, THTTS repeats the last syllable in the next segment.

A stream reserves one request slot when its first segment is ready. The
queue deadline applies to the first wait for the model. Subsequent segments
share the model with other admitted requests and wait for their turn.
New requests over the limit receive `tts-busy`. If the worker waits for
another segment for 30 seconds, it releases its slot. A resumed stream
keeps its audio state and applies for a new slot under the same limits.

Connections can stay idle between events. Once a client starts a Wyoming
frame it must finish within `THTTS_STREAM_IDLE_TIMEOUT_SECONDS` (30 seconds by
default). Each declared JSON data or binary payload section is limited to
1 MiB. Send longer replies as a sequence of text chunks. A malformed or
incomplete frame closes that connection.

On shutdown, idle connections close immediately. An active reply can finish
within `THTTS_SHUTDOWN_GRACE_SECONDS` (15 seconds by default). Set the container
stop timeout longer than this grace period to allow time for process cleanup.

One-shot requests end with `audio-stop` even on empty results or errors.
After an invalid chunk or synthesis failure, the handler ignores further
text until `synthesize-stop`, then closes any open audio and returns
`synthesize-stopped`. Long F5 messages are checked against the sampler's
frame limit. VITS batches expanded text in groups of up to 200 characters
and checks the 512-token limit before every model call.

Only streamed chunks supply text during a streamed request. The service
ignores Home Assistant's full-message `synthesize` mirror to prevent replay.

## Configuration

Resolution order is **CLI > canonical environment variable > legacy alias >
default**. Empty values are unset. A conflicting canonical and legacy value is
a startup error. Every non-empty legacy name emits one startup warning, even
when its canonical counterpart has the same value. Legacy names and upper-case
backend values are accepted only for this compatibility release.

| Canonical variable | Default | Legacy alias / meaning |
| --- | --- | --- |
| `THTTS_BACKEND` | `vits` | Use `vits`, `f5-v1`, or `f5-v2`. `VITS`, `F5_V1`, `F5_V2`, `F5-THV1`, `F5-THV2`, `F5TH`, `V1`, and `V2` are temporary aliases. |
| `THTTS_HOST` | `0.0.0.0` | Unchanged. |
| `THTTS_PORT` | `10200` | Unchanged. |
| `THTTS_LOG_LEVEL` | `INFO` | Unchanged. |
| `THTTS_DEVICE` | `auto` | Unchanged; now applies to VITS and F5. |
| `THTTS_MAX_CONCURRENT_SYNTHESES` | `1` | `THTTS_MAX_CONCURRENT`; F5 currently rejects values other than `1` until a dedicated concurrency stress test approves them. |
| `THTTS_MAX_QUEUED_SYNTHESES` | `2` | Additional request slots. Use `0` to reject new requests when all active slots are reserved. |
| `THTTS_MAX_QUEUE_SECONDS` | `30` | Maximum initial wait for the model on each admission. |
| `THTTS_VITS_MODEL` | `VIZINTZOR/MMS-TTS-THAI-FEMALEV2` | `THTTS_MODEL` (VITS only) |
| `THTTS_F5_CHECKPOINT_FILE` | selected profile | `THTTS_CKPT_FILE` |
| `THTTS_F5_VOCAB_FILE` | selected profile | `THTTS_VOCAB_FILE` |
| `THTTS_F5_REFERENCE_AUDIO` | selected profile sample | `THTTS_REF_AUDIO` |
| `THTTS_F5_REFERENCE_TEXT` | selected profile transcript | `THTTS_REF_TEXT` |
| `THTTS_F5_SPEED` | `1.0` | `THTTS_SPEED`, `THTTS_SPEAK_SPEED` |
| `THTTS_F5_NFE_STEPS` | `24` | `THTTS_NFE_STEPS`; set `32` to retain the previous sampling/quality setting. |
| `THTTS_VOICES_FILE` | unset | `THTTS_VOICES_YAML` |
| `THTTS_STREAM_IDLE_FLUSH_MS` | `220` | `THTTS_MAX_WAIT_MS` |
| `THTTS_STREAM_IDLE_TIMEOUT_SECONDS` | `30` | Release a reservation after this long waiting for a segment. Disconnect if a socket write stalls for this long. |
| `THTTS_STREAM_MIN_SEGMENT_CHARS` | `15` | `THTTS_MIN_SENT_CHARS` |
| `THTTS_STREAM_TARGET_CHARS` | `48` | New; formerly hard-coded. |
| `THTTS_STREAM_MAX_SEGMENT_CHARS` | `180` | New; formerly hard-coded. |
| `THTTS_SHUTDOWN_GRACE_SECONDS` | `15` | New maximum time to let active requests finish after SIGTERM. |

CLI equivalents are available through `thtts --help`. Startup summaries and
deprecation warnings never include source text, reference transcripts, or
model/reference paths.

When a legacy name is present, boot logs a copyable migration line for that
exact key. The right-hand side deliberately uses a shell/Compose placeholder,
so the log does not reveal a private value:

```text
Deprecated configuration: THTTS_CKPT_FILE will be removed in the next breaking release. Replace it with: THTTS_F5_CHECKPOINT_FILE=${THTTS_CKPT_FILE}
Deprecated configuration: THTTS_BACKEND=F5_V1 will be removed in the next breaking release. Replace it with: THTTS_BACKEND=f5-v1
```

For the first example, replace the old line with
`THTTS_F5_CHECKPOINT_FILE=${THTTS_CKPT_FILE}` in a shell-style configuration,
or use the same source value under `THTTS_F5_CHECKPOINT_FILE` in an
environment map. Do not retain the old key merely because the new key is also
set: it will still warn until removed.

### Upcoming-version migration

Replace a former F5 v1 deployment such as this:

```bash
# THTTS_BACKEND=F5_V1
# THTTS_MAX_CONCURRENT=1
# THTTS_CKPT_FILE=/models/f5.pt
# THTTS_REF_AUDIO=/voices/default.wav
```

with this exact upcoming compatibility-release configuration:

```bash
THTTS_BACKEND=f5-v1 \
THTTS_HOST=0.0.0.0 \
THTTS_PORT=10200 \
THTTS_DEVICE=auto \
THTTS_MAX_CONCURRENT_SYNTHESES=1 \
THTTS_F5_CHECKPOINT_FILE=/models/f5.pt \
THTTS_F5_REFERENCE_AUDIO=/voices/default.wav \
thtts
```

See [CHANGELOG.md](CHANGELOG.md) for the operator-facing migration notice.

### F5 voice list

Set `THTTS_VOICES_FILE` to a YAML list to expose multiple F5 reference voices:

```yaml
- name: default
  attribution:
    name: VIZINTZOR/F5-TTS-THAI
    url: https://huggingface.co/VIZINTZOR/F5-TTS-THAI
  languages: ["th", "th-TH"]
  description: Default Thai voice
  version: "1.0"
  ref_sound_path: /voices/default.wav
  ref_sound_sentence: ฉันเดินทางไปเที่ยวที่จังหวัดเชียงใหม่ในช่วงฤดูหนาวเพื่อสัมผัสอากาศเย็นสบาย
```

An explicitly configured voice file is fail-closed: invalid YAML, duplicate
names, missing required fields, and missing reference audio stop startup rather
than silently using another voice. The built-in F5 `default` and
`thai-default` compatibility names remain available when no file is supplied.

## Docker

The images use `thtts` directly and probe `describe` for readiness. Mount
`/data` to retain model downloads: `HF_HOME`, `CACHED_PATH_CACHE_ROOT`, and
`XDG_CACHE_HOME` are already set beneath that directory.

```yaml
services:
  thtts:
    image: ghcr.io/zen3515/thtts:latest
    restart: unless-stopped
    ports: ["10200:10200"]
    volumes: ["./thtts-data:/data"]
    environment:
      THTTS_BACKEND: f5-v1
      THTTS_DEVICE: auto
      THTTS_MAX_CONCURRENT_SYNTHESES: "1"
      NVIDIA_VISIBLE_DEVICES: all
      NVIDIA_DRIVER_CAPABILITIES: compute,utility
```

For Pascal GPUs, use `ghcr.io/zen3515/thtts:cuda126-sm61` (also tagged
`pascal`) on `linux/amd64`. Configure NVIDIA Container Toolkit on the host
and grant the container GPU access with `--gpus all` or Compose `gpus: all`.

Both images include the FFmpeg 5 shared libraries used by TorchAudio. The
build tests audio decoding, Thai and English phonemes, and Vocos features
offline. The container and standalone health checks follow `THTTS_HOST` and `THTTS_PORT`.
Wildcard listeners use the corresponding loopback address. The probe requires
an installed TTS service with at least one installed voice.

F5 loads the checkpoint in system RAM before transferring the model to the
GPU to reduce peak GPU memory use. With `THTTS_DEVICE=auto`, a CUDA memory
or compatibility error during startup triggers one CPU retry. To require
GPU execution, set `THTTS_DEVICE=cuda`. Check the `TTS backend ready` log
for the selected device. Before reporting readiness, CUDA runs a short
two-step F5 synthesis with the first configured voice and discards the
audio. This moves initialization into startup. Actual replies still use
the configured sampling steps. Model and cache errors report the failed load step.

Wyoming TCP has no built-in authentication or TLS. Bind it to a trusted local
network, firewall it, or put an appropriate authenticated tunnel/proxy in front
of it; do not expose the listener directly to the public Internet.

## Compatibility and testing

For one compatibility release, the old script paths forward to the packaged
service and emit a deprecation warning:

```bash
python src/wyoming_thai_vits.py --model-id VIZINTZOR/MMS-TTS-THAI-MALEV2
python src/wyoming_thai_f5.py --model-version v2
```

Run the non-model validation lane without downloads:

```bash
uv lock --check
uv run ruff check src/thtts tests
uv run pytest -q
uv build
```

The opt-in real-model oracle suite is deliberately separate. It requires a
local JSON manifest that records model/reference hashes, platform, fixed Thai
input, exact PCM hashes when deterministic, or calibrated signal bounds when
not. Start from `tests/integration/model-oracles.example.json`, keep approved
audio artifacts private when their license disallows redistribution, and run:

```bash
THTTS_RUN_MODEL_TESTS=1 \
THTTS_MODEL_ORACLE_MANIFEST=/secure/model-oracles.json \
uv run pytest -m integration -q
```
