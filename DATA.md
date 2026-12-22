# Data

| Input | Used for | Source | Prepared by |
|---|---|---|---|
| `<data dir>` | training and JET | [Behavior-SD](https://huggingface.co/datasets/yhytoto12/behavior-sd) (CC BY 4.0), two-speaker spoken dialogues | `prepare_data.sh fetch`, `align`, `records` |
| `<FDB root>` | evaluation | [Full-Duplex-Bench v1.0](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v1_v1.5/dataset/README.md) | download |
| `<sessions dir>` | long-session cost | [otoSpeech-full-duplex-task-oriented-20h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-task-oriented-20h) (CC BY 4.0, gated) | `prepare_data.sh sessions` |

## Behavior-SD records

Behavior-SD gives each conversation as a two-channel 22.05 kHz flac (channel `i` is speaker `i`) and the text of its utterances and
backchannels. The release has no word times, so `align` adds them with `Qwen/Qwen3-ForcedAligner-0.6B`.

```
scripts/prepare_data.sh fetch   <Behavior-SD dir>                                  # environment/data.yml, about 180 GB
scripts/prepare_data.sh align   <Behavior-SD dir> <aligned dir>                    # environment/align.yml, one process per GPU
scripts/prepare_data.sh records <Behavior-SD dir> <aligned dir> <data dir>         # environment/data.yml
```

`records` writes one JSON line per conversation and copies the audio to `<data dir>/audio/<split>/<shard>/`.

| File | Split | Conversations |
|---|---|---|
| `records.jsonl` | train | 105,178 (`duplexkv/data/train_excluded.txt` lists the 1,139 left out) |
| `validation.jsonl` | validation | 932 |
| `test.jsonl` | test | 925 |

| Field | Content |
|---|---|
| `audio_path` | flac file, relative to `<data dir>` |
| `scripts` | two lists, one per channel, of `{"word", "start", "end"}` in seconds |
| `events` | backchannels and other non-speech spans as `{"ch", "start", "end", "kind"}` |
| `clip_sec`, `speak_first`, `include_in_training` | clip bounds, the channel that speaks first, the channels trained as the speaking side |

## Full-Duplex-Bench v1.0

Point `<FDB root>` at the folder that holds the task directories. Each sample is a directory `<FDB root>/<task>/<id>/`.

| Task | Samples | Files per sample |
|---|---|---|
| `synthetic_user_interruption` | 200 | `input.wav`, `context.wav`, `interrupt.wav`, `interrupt.json` |
| `candor_turn_taking` | 119 | `input.wav`, `turn_taking.json` |

## otoSpeech sessions

The cost measurement serves five 20-minute sessions. Each session directory holds `input.wav`, the user channel of one recording at
16 kHz. The repository is gated, so the Hugging Face account must accept its terms first.

```
hf download otoearth/otoSpeech-full-duplex-task-oriented-20h --repo-type dataset --include "data/train/*" --local-dir <otoSpeech dir>
scripts/prepare_data.sh sessions <otoSpeech dir> <sessions dir>                  # environment/data.yml
```
