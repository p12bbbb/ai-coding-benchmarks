# AI Coding Benchmarks · AI 编程工具实测

Small, reproducible hands-on benchmarks of AI coding CLIs. Every episode keeps the original task, hidden tests, exact CLI flags, and raw logs/results.

小而可复现的 AI 编程 CLI 实测合集。每期保留原始题目、隐藏测试、完整命令参数和原始结果数据，不刷榜，不挑好结果发。

Updates on X / X 主页：**[@p12bbbb](https://x.com/p12bbbb)**

## Episodes · 实测目录

| # | Directory · 目录 | Task & Setup · 题目与设置 | Result Summary · 结果摘要 |
|---|---|---|---|
| 01 | [01-cli-compare/](01-cli-compare/) | `ttlcache.py` bug-fix + feature (`6` visible + `16` hidden tests); flagship `high` tier explicitly set via CLI flags (`2` rounds × `3` CLIs = `6` runs) · 单题修 bug + 补功能；显式对齐三家旗舰 `high` 档，每家 2 轮共 6 次 | All 6 runs passed `16/16` hidden tests. Same machine: Codex `42.5–45.7 s` vs agy `365.8–401.1 s` (~8.7× median); Claude ran on another Linux host (`31.5–35.5 s`, reference only) · 全部满分；同机 Codex 42.5–45.7 秒 vs agy 365.8–401.1 秒，Claude 为异机仅供参考 |

![01 flagship high-tier comparison](01-cli-compare/cli-compare-v2.png)

## Principles · 实测原则

- Explicit `--model` and reasoning/effort flags — never rely on local default configs. 命令行显式指定模型和推理档位，不吃本地默认配置。
- Fresh git repo per run; hidden tests are graded only after the agent finishes. 每次从干净仓库重开；隐藏测试在跑完后再覆盖评分。
- Small sample sizes are never presented as general rankings; cross-host timings are never directly compared. 单题小样本不下泛化结论，不同机器不直接比耗时。

## Quick Check · 本地运行测试

```bash
cd 01-cli-compare
python -m pytest -q
# or:
uv run --with pytest pytest -q test_visible.py test_hidden.py
```

Note: The untouched `ttlcache.py` template intentionally fails part of the suite (`4/6` visible, `4/16` hidden). See [`01-cli-compare/RESULTS.md`](01-cli-compare/RESULTS.md) for full commands, versions, and raw results.

License: [MIT](LICENSE)
