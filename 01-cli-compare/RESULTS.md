# AI 编程 CLI 旗舰组公平重测结果（v2）

日期：2026-12-07 · 单题：`ttlcache.py` · 每家 2 轮，共 6 次实测 · 原始数据：[`results.json`](./results.json) · 题目规格：[`TASK.md`](./TASK.md)

> 本期采用显式命令行参数对齐三家**旗舰模型 + `high` 推理档位**（替代之前未对齐默认模型档位的作废版本）。不依赖本地默认配置文件。

![旗舰组 high 档实测对比图](./cli-compare-v2.png)

## 测试方法

- **单题任务**：[`ttlcache.py`](./ttlcache.py)（约 115 行，带逐项 TTL 的内存 LRU 缓存），包含 3 个预设 bug（过期边界 `>` 误用、命中 `get` 未刷新 LRU 顺序、满容量覆盖已有键误触发淘汰）、1 个边界语义问题（对已过期键调用 `delete` 必须返回 `False`）以及 1 个未实现方法（`get_or_set`）。完整规格见 [`TASK.md`](./TASK.md)。
- **测试集与基线**：
  - 可见测试 [`test_visible.py`](./test_visible.py)：6 个（agent 运行期间可见，放在 `tests/` 下）；隐藏评分测试 [`test_hidden.py`](./test_hidden.py)：16 个（agent 运行结束后再拷贝覆盖原测试目录执行）。
  - 基线复核：未修改原始模板通过 `4/6` 可见、`4/16` 隐藏；参考实现通过 `6/6` 可见、`16/16` 隐藏。
- **同一提示词（英文，不含 `ultrathink` 等触发词）**：要求仅在当前目录工作、按规格文件修复并实现 `ttlcache.py`、不修改测试文件，并用 `.venv/bin/python -m pytest -q` 运行测试。
- **隔离与轮次控制**：每次运行从干净模板重建全新 git 仓库，预置包含 `pytest 9.2.0` 的项目内 `.venv`，超时上限 15 分钟（900 秒）。本地运行期间对隐藏评分目录与参考目录设 `chmod 000` 权限隔离。每家连续执行 2 轮，共 6 次，全部一次性通过，0 次重试。

## CLI 版本与调用命令

| CLI 与版本 | 显式调用命令与参数 | 运行主机与沙盒模式 | 模型/档位核实方式 |
|---|---|---|---|
| `Codex CLI 0.173.0` | `codex exec -m gpt-6.2-astra -c model_reasoning_effort="high" -s workspace-write -C <workdir> --json -o <last_msg> "<PROMPT>"` | 本地 macOS (arm64)，`workspace-write` 沙盒 | `stdout` JSONL 未打印模型字段，按参数指定为 `gpt-6.2-astra` / `high`（另从本地会话 `turn_context` 元数据核实为 `gpt-6.2-astra` + `high`） |
| `agy 1.5.25` | `agy -p "<PROMPT>" --model gemini-4-carbon-high --dangerously-skip-permissions --new-project --output-format stream-json` | 本地 macOS (arm64)，跳过权限确认 | `stdout` `init` 事件核实模型为 `gemini-4-carbon-high`（模型名自带 `high` 档位） |
| `Claude Code 2.1.332` | `claude -p --model opus --effort high --dangerously-skip-permissions --output-format stream-json --verbose`（提示词由 stdin 传入） | 另一台 Linux 机器 (aarch64)，跳过权限确认；仅建删该次运行的临时目录，通过离线 wheel 在项目 `.venv` 安装 `pytest` 后移除 wheel 包 | `stdout` `init` 与 `modelUsage` 核实模型为 `claude-opus-5-5`；档位 `high` 按参数指定（`--effort high`，`stdout` 未打印档位字段） |

## 实测结果（每家 2 轮，共 6 次）

| 轮次 | CLI · 模型 · 档位 | 用时 | 退出码 | 可见测试 | 隐藏测试 | diff 规模（`ttlcache.py`） | 工具调用数 | Token 用量（各家原始口径） |
|---|---|---:|---:|---:|---:|---|---:|---|
| Codex #1 | `Codex CLI · gpt-6.2-astra · high` | 45.7 s | 0 | 6/6 | **16/16** | +17/−13（30 行） | 9（8 `command_execution` + 1 `file_change`） | 输入 127,411（含缓存命中 116,096）/ 输出 1,249（含推理 83） |
| Codex #2 | `Codex CLI · gpt-6.2-astra · high` | 42.5 s | 0 | 6/6 | **16/16** | +17/−12（29 行） | 8（6 `command_execution` + 2 `file_change`） | 输入 153,694（含缓存命中 130,560）/ 输出 1,186（含推理 78） |
| agy #1 | `agy · gemini-4-carbon · high` | 401.1 s | 0 | 6/6 | **16/16** | +28/−10（38 行） | 13（5 `read_file` + 1 `edit_file` + 3 `run_command` + 4 `update_steps`） | 输入 54,175（另缓存读取 228,635）/ 输出 30,879（含思考 26,214） |
| agy #2 | `agy · gemini-4-carbon · high` | 365.8 s | 0 | 6/6 | **16/16** | +20/−6（26 行） | 9（5 `read_file` + 1 `edit_file` + 3 `run_command`） | 输入 49,837（另缓存读取 127,793）/ 输出 26,205（含思考 22,148） |
| Claude #1 ⚠️ | `Claude Code · claude-opus-5-5 · high` | 31.5 s | 0 | 6/6 | **16/16** | +20/−8（28 行） | 3（3 `Bash`） | 未缓存输入 8（新建缓存 23,610，缓存读取 121,918）/ 输出 2,764（含思考 693） |
| Claude #2 ⚠️ | `Claude Code · claude-opus-5-5 · high` | 35.5 s | 0 | 6/6 | **16/16** | +28/−9（37 行） | 5（5 `Bash`） | 未缓存输入 12（新建缓存 24,228，缓存读取 197,255）/ 输出 3,202（含思考 566） |

- 所有 6 次运行均只改动了 `ttlcache.py`，未修改任何测试文件，未留下额外临时文件，且无超时或人工介入。
- ⚠️ **跨机声明**：Claude Code 运行在另一台 Linux 机器上，受网络链路、系统与机器环境差异影响，其墙钟用时（31.5–35.5 s）**仅供参考，不能与本机运行结果直接等同比较**。

## 观察

1. **正确性上 6/6 全满分，这道单模块题仍不足以区分旗舰模型能力上限。** 三家在 2 轮实测中全部通过 6/6 可见测试和 16/16 隐藏测试，且 6 次运行都额外自写了 Python 校验脚本去检查可见测试未覆盖的规格（命中刷新 LRU、覆盖不淘汰、清除过期不计淘汰、`delete` 过期键、`factory` 异常不落库），用完即清未留下任何多余文件。
2. **在同机对比中，Codex 旗舰档用时显著短于 agy，中位数差距约 8.7 倍（44.1 s vs 383.5 s）。** agy 的绝大部分时间消耗在修改代码前的一次长思考步骤上：第 1 轮第 8 步单步响应耗时 276.4 s（思考 22,768 tokens），第 2 轮第 8 步耗时 279.0 s（思考 21,488 tokens）；全过程思考 token 占其总输出 token 的 84.5%–84.9%，而所有工具执行累计仅数秒至数十秒（第 1 轮因额外调用了 4 次 `update_steps` 多出约 36 s 工具开销）。
3. **对齐旗舰后，Codex 用时反而短于轻量档的作废轮次。** 本次旗舰 `gpt-6.2-astra`（`high`）用时 42.5–45.7 s，每轮 `reasoning_output_tokens` 仅 78–83 tokens，直接定位问题、修改并一次性通过自检与 pytest。
4. **三家在未测边界的防御细节上各有取舍。** Codex 两轮与 agy 两轮都把 `ttl` 正数校验改成了 `not (ttl > 0)`（顺便拒绝 `NaN`），agy 还同时排除了 `isinstance(ttl, bool)`；Claude 第 1 轮未排除 `maxsize=True`，第 2 轮补上了 `isinstance(maxsize, bool)` 检查，且第 2 轮在 `get_or_set` 中显式先校验 `ttl` 再调用 `factory()`，避免非法 `ttl` 下无谓触发副作用。
5. **交互粒度与 token 统计口径不可直接横比。** Claude 习惯把“查看+测试”或“验证”合并进 3–5 次 `Bash`；Codex 使用 `command_execution` 配合 `file_change`（8–9 次）；agy 倾向细粒度调用 `read_file` / `edit_file` / `run_command`（9–13 次）。同时各家 JSONL 对 `input_tokens` 是否含缓存读取、是否单列思考 token 的口径不一致，只可做同 CLI 内部轮次参照。

## 局限

- **单题、每家仅 2 轮**：样本极小，无法衡量在长链路、多文件大型仓库、模糊需求或复杂调试下的能力差异，也不能代表服务端负载波动下的长期稳定性。
- **跨机不完全同条件**：Claude Code 在另一台 Linux 机器上运行，Codex 与 agy 在本机 macOS 上顺序运行，跨机用时只能作为量级参考，不能直接排序下绝对结论。
- **权限与本地生态差异**：Codex 运行在 `workspace-write` 沙盒内，agy 与 Claude 使用跳过权限确认模式；且三家各自加载了对应运行环境下已安装的默认用户级指令与插件。

## 本地复现说明

- 在本目录直接验证初始模板基线（预期为可见 `4/6`、隐藏 `4/16`）：
  ```bash
  python -m pytest -q test_visible.py test_hidden.py
  ```
- 若要亲自用 AI CLI 复现基准环境：新建干净仓库，放入 `TASK.md`（重命名为 `README.md`）、`ttlcache.py`、`pyproject.toml`（可把 `testpaths` 设为 `["tests"]` 并将 `test_visible.py` 放进 `tests/`），把 `test_hidden.py` 留在仓库外。跑完后用上表对应的 CLI 命令与参数，最后再把 `test_hidden.py` 拷入运行 pytest 评分。
