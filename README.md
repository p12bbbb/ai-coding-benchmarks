# AI Coding & Inference Benchmarks · AI 工具与模型实测

Small, reproducible hands-on benchmarks of AI coding CLIs and open-weight LLM inference. Every episode keeps the raw configs/scripts, exact CLI flags or engine versions, and full raw JSON results.

小而可复现的 AI 编程 CLI 与开源大模型推理实测合集。每期保留原始脚本、完整参数和原始 JSON 数据，不刷榜，不挑好结果发。

Updates on X / X 主页：**[@p12bbbb](https://x.com/p12bbbb)**

## Episodes · 实测目录

| # | Directory · 目录 | Task & Setup · 题目与设置 | Result Summary · 结果摘要 |
|---|---|---|---|
| 01 | [01-cli-compare/](01-cli-compare/) | `ttlcache.py` bug-fix + feature (`6` visible + `16` hidden tests); flagship `high` tier explicitly set via CLI flags (`2` rounds × `3` CLIs = `6` runs) · 单题修 bug + 补功能；显式对齐三家旗舰 `high` 档，每家 2 轮共 6 次 | All 6 runs passed `16/16` hidden tests. Same machine: Codex `42.5–45.7 s` vs agy `365.8–401.1 s` (~8.7× median); Claude ran on another Linux host (`31.5–35.5 s`, reference only) · 全部满分；同机 Codex 42.5–45.7 秒 vs agy 365.8–401.1 秒，Claude 异机仅供参考 |
| 02 | [02-colab-llm/](02-colab-llm/) | 6 open-weight `7B–14B` models on single NVIDIA L4 (`22.49 GiB`), `vLLM 0.34.0`, `500` in / `256` out tokens, `3×` median · 单卡 Colab L4 上 6 组开源模型推理速度、并发吞吐与显存对比 | `Qwen3-14B-AWQ` (`27.75` / `166.22 tok/s`, `9.44 GiB` weights) beat `Qwen3-8B` BF16 (`16.51` / `113.63 tok/s`, `15.27 GiB`); `Qwen3-8B-AWQ` hit `45.85` / `276.42 tok/s`; `Gemma-4-E4B-it` (`BF16`, PLE `4.5B` effective) hit `25.73` / `181.87 tok/s` (efficiency only, accuracy not measured) · 14B AWQ 反超 8B BF16（未测精度折损） |

![01 flagship high-tier comparison](01-cli-compare/cli-compare-v2.png)

![02 L4 inference speed comparison](02-colab-llm/colab-llm-speed.png)

## Principles · 实测原则

- Explicit model, effort, and engine parameters — never rely on silent local defaults. 显式指定模型、推理档位与引擎参数，不吃默认配置。
- Fresh isolated runs per round; hidden tests or warmup/repeats are enforced consistently. 每轮独立隔离；隐藏测试或预热/多轮中位数统一执行。
- Small sample sizes are never presented as general rankings; scope and limitations are always stated. 小样本不下泛化结论，每期写清边界与局限。

## Quick Check · 快速复现

- **01-cli-compare**:
  ```bash
  cd 01-cli-compare
  python -m pytest -q
  ```
  (The untouched `ttlcache.py` template intentionally passes `4/6` visible and `4/16` hidden; see [`01-cli-compare/RESULTS.md`](01-cli-compare/RESULTS.md).)

- **02-colab-llm**:
  Run [`02-colab-llm/bench.py`](02-colab-llm/bench.py) on a 24GB L4 GPU with `vLLM 0.34.0` (`python bench.py --out results.json --backend vllm`), and see [`02-colab-llm/RESULTS.md`](02-colab-llm/RESULTS.md).

License: [MIT](LICENSE)
