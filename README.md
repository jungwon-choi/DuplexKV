# DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models

> Jungwon Choi<sup>1</sup>, Saehoon Kim<sup>2</sup>, Byungseok Roh<sup>2</sup>, Juho Lee<sup>1</sup><br>
> <sup>1</sup>KAIST AI, <sup>2</sup>Kakao

[![arXiv](https://img.shields.io/badge/arXiv-2612.29415-b31b1b.svg)](https://arxiv.org/abs/2612.29415)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13.svg)](https://openreview.net/forum?id=w0IpAgNFDP)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://jungwon-choi.github.io/DuplexKV/)

Official implementation of DuplexKV (ICLR 2027).

## News

- **[2026.12]** 🎉 DuplexKV is accepted to **ICLR 2027**!

## Overview

<p align="center"><img src="assets/overview.png" width="100%" alt="Overview of DuplexKV and JET"></p>

Full-duplex spoken dialogue models listen and speak at once, and every audio frame of both speakers appends key-value states to the
cache, so the cache grows with elapsed session time, even during silence. DuplexKV keeps this cache within a fixed budget of $M$
tokens. A lightweight $L_0$-Gate, trained jointly with the backbone under that budget, scores the cached tokens and is combined with
attention and recency to choose the tokens to evict. Eviction can still leave the model taking the turn while its reply loses content,
a failure that the next-token loss tracks poorly. Judged Eviction Tuning (JET) therefore tunes the gate on an LLM judge's verdicts
about the replies the model generates under eviction. The code supports MiniCPM-o 4.5 and Raon-SpeechChat.

## Installation

```
conda env create -f environment/minicpm.yml      # MiniCPM-o 4.5
conda env create -f environment/raon.yml         # Raon-SpeechChat
scripts/fetch_upstream.sh                        # Raon-Speech and Full-Duplex-Bench at the commits in external/PINS
FETCH_WEIGHTS=1 scripts/fetch_upstream.sh        # also the pinned MiniCPM-o 4.5 and Raon-SpeechChat weights (about 19 GB each)
```

The weights are written to `external/MiniCPM-o-4_5` and `external/Raon-SpeechChat-9B`, and `<backbone dir>` below is one of these
directories. The transcription step of the Full-Duplex-Bench scorers runs in the MiniCPM-o environment for both backbones.

## Data

```
scripts/prepare_data.sh fetch    <Behavior-SD dir>                               # Behavior-SD release, about 180 GB
scripts/prepare_data.sh align    <Behavior-SD dir> <aligned dir>                 # word alignment, one process per GPU
scripts/prepare_data.sh records  <Behavior-SD dir> <aligned dir> <data dir>      # training, validation and test records with audio
scripts/prepare_data.sh sessions <otoSpeech dir> <sessions dir>                  # long sessions for the cost measurement
```

Behavior-SD dialogues train the gate and feed JET, the Full-Duplex-Bench v1.0 release (`<FDB root>`) is the
evaluation set, and otoSpeech recordings give the long sessions of the cost measurement. Each input, its record format and the
environment of each step are described in [DATA.md](DATA.md).

## Training

```
scripts/train.sh minicpm <backbone dir> <data dir> <out dir>     # 1 node x 8 GPUs
scripts/train.sh raon    <backbone dir> <data dir> <out dir>     # 2 nodes x 8 GPUs
```

The run trains the gate jointly with the language model of the backbone and writes `gate.pt`, `backbone.pt`, `config.yaml` and
`train_log.tsv` to `<out dir>`. The first argument selects `configs/<name>.yaml`, and multi-node runs take `NNODES`, `NODE_RANK`,
`MASTER_ADDR` and `MASTER_PORT`. `minicpm_fullkv` and `raon_fullkv` train the Full KV fine-tune, which has no gate and writes
`backbone.pt` only.

## JET

The four stages run in order and start from the `gate.pt` and `backbone.pt` of the training run.

```
scripts/jet.sh rollout <minicpm|raon> <backbone dir> <gate.pt> <data dir> <work dir> <rollouts dir>
scripts/jet.sh judge   <rollouts dir> <verdicts dir> <base url> <model name>
scripts/jet.sh build   <minicpm|raon> <backbone dir> <data dir> <rollouts dir> <verdicts dir> <labels file>
scripts/jet.sh train   <minicpm|raon> <backbone dir> <data dir> <out dir> <labels file> <gate.pt> <backbone.pt>
```

* `rollout` runs the gate at $M = 32$ over the training dialogues.
* `judge` sends the rollouts to an OpenAI-compatible endpoint that serves the judge model (Qwen3.8-27B on vLLM with thinking disabled
  in the paper) and reads the key from `OPENAI_API_KEY`.
* `build` converts the verdicts into labels on the training items of the backbone.
* `train` tunes the gate on the labels with the backbone of the training run and writes `gate.pt` only.

## Evaluation

```
export OPENAI_API_KEY=...
scripts/evaluate.sh <minicpm|raon> <backbone dir> <FDB root> <out dir> \
    --task synthetic_user_interruption --gate <gate.pt> --backbone-state <backbone.pt> --budget 64 \
    --judge-model gpt-5.6-luna --judge-effort none
```

`<out dir>/scores_synthetic_user_interruption.json` holds the
interruption Judge (mean rating over the episodes with TOR = 1), the number of those episodes and TOR. `--task candor_turn_taking`
reports TOR and the Turn-taking Judge. Generation can be split with `--stages generate --shard i --num-shards n`, followed by one run
of `--stages transcribe score` over the complete output.

| Setting | Flags |
|---|---|
| Full KV | `--full-kv` |
| Full KV fine-tune | `--full-kv --backbone-state <fine-tune backbone.pt>` |
| DuplexKV | `--gate <gate.pt> --backbone-state <backbone.pt> --budget M` |
| DuplexKV + JET | `--gate <JET gate.pt> --backbone-state <backbone.pt> --budget M` |
| StreamingLLM | `--weights 0 0 1 --budget M` |

`--realtime` serves with the fixed-width step and its CUDA graph.

The cost measurement serves the long sessions and records the timing of every step:

```
python -m duplexkv.eval.cost --backbone <minicpm|raon> --model-dir <backbone dir> --sessions <sessions dir> --out <out dir> \
    --budget 64 [--full-kv | --gate <gate.pt> --backbone-state <backbone.pt>]
```

## Checkpoints

| File | Content | Flag |
|---|---|---|
| `gate.pt` | gate weights `norm.weight`, `proj.weight`, `proj.bias` in float32 | `--gate` |
| `backbone.pt` | language-model tensors updated in training, bfloat16, named as in `model.state_dict()` | `--backbone-state` |

`backbone.pt` is applied over the released backbone in `<backbone dir>`, so the tensors it leaves out keep the released values.

The compiled audio decoder of Raon-SpeechChat gives outputs that depend on the node. `--no-compile-audio` serves without compilation
for reproducible runs.

## Acknowledgments

Built on [Raon-Speech](https://github.com/krafton-ai/Raon-Speech), [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)
and [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5). MiniCPM-o 4.5 is released under Apache 2.0 and Raon-SpeechChat
under CC BY-NC 4.0.

## Citation

```bibtex
@inproceedings{choi2027duplexkv,
  title     = {DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models},
  author    = {Choi, Jungwon and Kim, Saehoon and Roh, Byungseok and Lee, Juho},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
