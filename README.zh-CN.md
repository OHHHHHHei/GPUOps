# GPUOps

[English](README.md) | [简体中文](README.zh-CN.md)

GPUOps 是连接人类、终端 Agent 与 GPU 服务器的轻量任务中间层。它通过已有的 SSH 连接管理 Linux NVIDIA 服务器，为实验提供 GPU 监控、持久化队列、自动选卡、任务状态、日志查询和取消能力，并配有可选的 Web 控制台。

人类和 Agent 使用同一套 CLI。每台服务器只需在当前用户下运行一个 Worker，无需开放监听端口；任务被接收后，即使控制端离线，服务器也会继续调度和执行。

GPUOps 负责运行已经准备好的实验命令。实验项目负责代码、环境、数据和指标分析，可按需接入[数据盘和 checkpoint 保护](docs/CHECKPOINTS.md)。目前支持 macOS、Linux 等 POSIX 控制端，以及 Linux NVIDIA 服务器。暂不支持 Windows 控制端和非 NVIDIA 加速器。

## 安装

控制端需要 Python 3.10+、OpenSSH（`ssh` 和 `scp`）、Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。当前 0.7.9 仍在开发中。要使用本文介绍的功能，请从源码安装，以下命令包含 Web 控制台。

```bash
git clone https://github.com/OHHHHHHei/GPUOps.git
cd GPUOps
uv tool install '.[web]'
gpuops version --json
```

安装完成后，可以在任意目录运行 `gpuops`。如果 uv 提示可执行文件目录不在 `PATH` 中，运行 `uv tool update-shell` 并重新打开终端。

如需正式版，请从 [GitHub Releases](https://github.com/OHHHHHHei/GPUOps/releases) 下载对应版本的 wheel，并按该版本的说明安装。GPUOps 尚未发布到 PyPI。请保持控制端和 Worker 使用同一构建。

如需参与开发，在仓库内运行 `uv sync --all-extras --frozen`，并在下文的 `gpuops` 命令前加上 `uv run`。详见[贡献指南](CONTRIBUTING.md)。

## 接入服务器

服务器需要具备以下条件：

- Linux、NVIDIA 驱动和 `nvidia-smi`。
- Python 3.10+，以及可用的 `venv`。
- 可访问的 Python 依赖源或本地依赖缓存。
- 用户主目录有足够的空间配额，供 GPUOps 在 1 GiB 的自有数据预算内安装和运行。
- 当前账户已经可以通过 SSH 登录。

假设你在 OpenSSH 配置中有一个可用的别名 `gpu-server`：

```bash
ssh gpu-server
```

确认登录正常后，回到控制端执行：

```bash
gpuops server add gpu-server --json
gpuops server list --json
gpuops status --json
```

`server add` 会复用版本相同且已就绪的安装、启动已停止的 Worker；服务器没有安装或版本不同时，从本地 GPUOps 安装包部署。确认 Worker 就绪后，才会写入控制端的服务器注册表。新服务器默认以 SSH 别名作为 ID；已有 GPUOps 安装会保留原有身份。任务清单中应使用返回的 `server.id`。

`status` 分别报告 GPU 采样状态和 `worker.ready`。即使 GPU 采样暂时不可用，已就绪的 Worker 仍可接收指定服务器的任务；任务会留在队列中，等待可靠的 GPU 状态后再启动。

## 提交实验

先在目标服务器上准备代码、运行环境和数据，再创建任务清单，例如 `job.json`。将命令、工作目录、服务器 ID 和显存需求替换为实验的实际值：

```json
{
  "api_version": "gpuops/v1",
  "id": "baseline-seed-42",
  "project": "example",
  "command": ["python", "train.py", "--seed", "42"],
  "working_directory": "/srv/experiments/example",
  "resources": {
    "host": "gpu-server",
    "gpu_count": 1,
    "memory_mib": 18000
  }
}
```

提交并查询：

```bash
gpuops submit job.json --json
gpuops job RUN_ID --json
gpuops logs RUN_ID --json
gpuops queue --json
gpuops history --json
```

CLI v2 的 `--json` 默认返回摘要。`history` 每页 10 条，沿用 `next_cursor` 翻页。
`recap`、`batch list` 和 `followup list` 用 `--offset` 传入 `next_offset` 继续查询。
查命令和环境用 `gpuops job RUN_ID --full --json`，查进程归属用 `gpuops status --server ID --full --json`。
精简日志先隐藏有效的进度和算力上报，再取最后 4 KiB。用 `gpuops logs RUN_ID --full --json` 查看原文。如果 `truncated` 为真且缺少关键报错，可加 `--tail-bytes 16384`。

保存返回的 `run_id`，并确认 `submission_state` 为 `"accepted"`。后续命令中的 `RUN_ID` 都替换为这个值。提交时会自动验证任务清单；若只想检查而不提交，可以运行 `gpuops validate job.json --json`。用 `gpuops schema job --json` 查看清单字段，校验失败时查 `validation_errors`。

一次提交多个清单时，控制端会先保存整批计划，再按顺序提交。标准错误流先显示批次 ID，最后的 JSON 包含 `batch_id` 和每一项的 `submissions[]`。换一个 Agent 也能在同一台控制机上接手。

```bash
gpuops submit baseline.json candidate.json --json
gpuops batch list --json
gpuops batch BATCH_ID --json
gpuops batch BATCH_ID --metrics --json  # 对比作业卡时、显存峰值、进度和分阶段算力
gpuops batch resume BATCH_ID --json  # 仅在中断或接收状态不明时使用
gpuops wait --batch BATCH_ID --json
gpuops recap --since 24h --json
gpuops recap --since 30d --summary --json
gpuops recap --since all --project NAME --summary --json
```

分次提交同一组对照实验时，首次就用 `gpuops submit baseline.json --batch comparison-01 --json` 创建新批次。后续在同一控制端沿用这个批次名，可以跨服务器。每次 `submit` 都会增加新作业。提交中断时用 `batch resume`，它沿用原始清单和 ID，已接收的作业即使运行失败也不会重跑。

提交时按主要用途填 `metadata.workload`，可选 `training`、`evaluation`、`inference`、`other`。在项目回顾中查看去重卡时趋势、训练卡时、标记覆盖率和消耗最高的三个失败作业。失败和重跑也会消耗卡时。旧作业未标记时，训练卡时只代表已知部分。[统计口径](docs/CLI_CONTRACT.md#workload-accounting)

训练程序可从下一轮开始按[示例](examples/compute.example.py)上报全局累计模型 FLOPs。作业详情显示阶段平均 TFLOP/s、每卡均值和已知硬件峰值下的 MFU。详见[上报说明](docs/COMPUTE.md)。

如果知道代码版本，可填入 `metadata.revision`。作业、批次和回顾的摘要以 `code_revision` 显示它。`gpuops job RUN_ID --json` 在 `explanation.details` 中提供失败线索 `failure` 和逐卡显存观测 `memory_peaks`。峰值是下界，需同时查看样本数和最长间隔。

可以在清单里写 `"metadata": {"purpose":"比较验证集损失","variant":"baseline","seed":"7","result_path":"out/base-7.json"}`。重跑也要同时更换程序的实际输出位置和 `result_path`。不同工作目录仍可能写到同一个绝对路径。GPUOps 只看文件时间与大小，作业成功、文件更新、结果有效需要分开判断。[健康观察](docs/JOB_HEALTH.md) 只记录活动和疑似异常，不会自动取消或重试。

排队时先看 `gpuops job RUN_ID --json` 的 `next_action`。显存暂时被占用时，`wait` 表示保持原有峰值申请并继续等待。符合条件的卡即使空出来也凑不够时，`adjust_resources` 提示重新评估任务或硬件。证据不足时按 `inspect_gpu_status` 查看显卡状态。

`gpuops job RUN_ID --json` 的 `explanation.details.queue_wait` 保留[排队时长和阻塞原因](docs/CLI_CONTRACT.md#queue-wait-observations)，作业启动后仍可查。用 `gpuops recap --since 24h --json` 查看已观测的原因汇总。没有记录的时段无法追溯。

训练程序输出 [GPUOPS_PROGRESS](docs/PROGRESS.md#job-query) 时，`explanation.details.progress` 给出最近一次有效的阶段和步数。预计剩余时间只针对当前阶段。失败后可先看最后进度，再按需读日志。

Web 的「项目回顾」按需读取排队、运行中和近期结束的作业，包含未登记 Follow-up 的实验。`gpuops batch note BATCH_ID --summary "需要确认评测口径" --needs-user --json` 可标记待决事项。决定后用同一命令更新结论，省略 `--needs-user`。作业卡时按任务累计，去重后卡时按同卡运行时段的并集统计，两者都不代表 GPU 利用率。

日常使用时省略 `resources.gpus`，Worker 会按指定服务器和 GPU 数量自动选择符合条件的物理显卡。只有明确需要固定卡号时，才设置 `gpus`。作业默认独占，`memory_mib` 表示每卡启动所需的空闲显存。设置 `exclusive: false` 可申请共享，每卡的 `memory_mib` 须为正数，从取得租约起预留到释放。默认每卡最多两个受管作业，运行时显存用量由作业决定。

`host: "auto"` 还会自动选择服务器。使用前，应确认所有候选服务器都在允许使用的范围内，并已准备好实验所需的代码、环境和数据。服务器选择在提交前确定，恢复提交时会沿用同一目标。

如果提交超时或响应不明确，先恢复已保存的请求：

```bash
gpuops reconcile RUN_ID --json
# 如果 CLI 退出前没有显示 Run ID，先查看待确认的请求：
gpuops reconcile --list --json
```

每次不带 `--run-id` 的新 `submit` 都会创建一次独立实验。对于结果不确定的提交，使用 `reconcile` 保留原请求身份，避免重复运行。取消受管任务时，执行 `gpuops cancel RUN_ID --reason "superseded" --json`，随后继续查询，直到任务进入终态。系统保留首次请求时间和当时提供的原因，重复取消不会覆盖。原因可能出现在签收结果中，请避免写入敏感信息。

## 保护数据盘上的 checkpoint

在任务清单的 `resources` 里加上 `output_disk`。下面的例子要求服务器上已有可写目录 `/data/run`，为下一次完整保存留出 12 GiB 可用空间。

```json
{"output_disk": {"directory": "/data/run", "min_free_mib": 12288}}
```

提交时会返回空间快照。分配 GPU 前，Worker 会重新检查，把同一文件系统上各作业的需求相加。空间不足时作业留在队列里，恢复后自动调度。其他程序仍然可以使用这部分空间。

要保护写到一半突然写满的情况，把[保存工具](examples/checkpoint.example.py)复制到训练项目，命名为 `checkpoint_saving.py`，并在训练代码里调用它。

```python
from checkpoint_saving import save_checkpoint

save_checkpoint("/data/run/latest.pt", lambda f: torch.save(state, f))
```

新文件写完并同步后才替换旧文件。磁盘写满或账户配额用尽时，进程保留上一次完整保存，在当前步等待重试，期间仍占用 GPU。超时设置、多卡同步和分片限制见[使用说明](docs/CHECKPOINTS.md)。

## 供 Agent 使用

任何能调用终端并解析 JSON 的 Agent 都可以使用 GPUOps。将 [Agent 使用指南](docs/AGENT_GUIDE.md) 和 [CLI 接口约定](docs/CLI_CONTRACT.md) 提供给它即可，不依赖特定 Agent 厂商、SDK 或 MCP 服务。

Codex 用户可以选择在当前机器上，或已注册服务器的 SSH 账户中，安装随包提供的 skill：

```bash
gpuops skill install --json
gpuops skill install --server gpu-server --json
```

安装位置为目标账户下的 `~/.codex/skills/gpu-infra`；如果该账户设置了 `CODEX_HOME`，则为 `$CODEX_HOME/skills/gpu-infra`。

Agent 也可以直接运行在服务器上。只要与 Worker 使用同一个 Unix 账户，就能从任意实验目录调用 `~/.local/bin/gpuops`，无需源码目录，也无需再 SSH 回这台服务器。

## Web 控制台

```bash
gpuops web
```

打开 [http://127.0.0.1:8787](http://127.0.0.1:8787)，即可查看物理 GPU 编号、进程归属、当前任务、分页历史、任务状态说明和有长度上限的日志。运行 `gpuops web --demo` 可以查看固定的演示数据。Web 服务只允许绑定回环地址。如需远程访问，请通过可信的隧道连接。

**GPU 总览** 顶部按作业显示正在运行的实验。点卡号定位显卡，点作业名查看详情。双卡训练只占一行，同卡上的不同作业分别显示。阶段预计结束时间只覆盖当前阶段。外部进程和临时占卡仍在下方硬件表中。

上报 [GPUOPS_COMPUTE](docs/COMPUTE.md) 后，可对照阶段平均和近期的 TFLOP/s、MFU，查看吞吐走势。近期按最近一段连续上报计算，最长 5 分钟，至少需要 2 分钟。较前一窗口下降 30% 以上时页面会提醒。多卡吞吐为合计，允许共享时 MFU 仍按整卡峰值计算。未上报、采样失败和离线分别显示。

「项目回顾」顶部和项目行显示已上报的模型计算量。选「全部时间」可查全部保留记录。作业的计算量按结束时间计入一次，包含失败和重试。覆盖率按已结束作业的全程卡时计算。展开「数据与统计口径」可查分类、缺报和异常。旧作业的汇总会在后台从保留的日志补全，日志已清理或程序从未上报的部分无法恢复。

在「项目回顾」选择时段和项目后，可以按作业、批次、用途或代码版本搜索，也可以只看需查看的作业。搜索包含尚未展开的批次，顶部统计仍覆盖所选项目和时段。完整回顾在 60 秒内可以复用。「历史」在同一次浏览中复用已看过的页面。点击「立即刷新」可重新查询。只想查卡时，可用 `gpuops recap --since 30d --summary --json` 跳过结果文件检查。

**临时占卡**。在「GPU 总览」的「作业预留」栏，空闲卡点「占卡」，只有一个本机 GPUOps 作业正在用的卡可点「结束后占卡」。逐卡填写下一轮预计需要的显存（GiB），时长为 1 到 30 分钟，默认 30 分钟。可以随时取消设置或提前释放。

Agent 可用 `gpuops status --json` 查看[交接后预计可用的显存和能否独占](docs/CLI_CONTRACT.md#temporary-holds-and-automatic-placement)。按训练所需的完整显存正常提交即可。当多台服务器都能满足整项作业且排队需求相同时，`host: "auto"` 优先复用已核实的占卡。同一 Worker 账户的其他聊天也能使用这些卡。

等待原作业结束期间不占额外显存、不计时。Worker 确认卡空闲后，启动一个只分配显存的 CUDA 进程，从启动时开始计时。请给 CUDA 上下文留一点余量。看到「占卡中」才表示分配成功。下一项选中该卡的本机 GPUOps 作业会自动接手，手动启动其他程序前先释放。卡仍可被外部程序使用，训练结束与占卡生效之间也可能被抢先。只在服务器允许时使用。[交接与释放规则](docs/REMOTE_WORKER.md#temporary-gpu-holds)。

作业运行后，只要 GPU 概览采到的日志能明确关联到该作业，队列就能显示训练或阶段的预计结束时间（ETA），无需逐个点开详情。日志无法估时时，如果实际启动时间加上 `schedule.expected_duration` 仍在未来，Web 会标注“提交时估计”。两种依据都不足时显示未知，已有的阶段进度仍会保留。新编写的训练程序可直接使用[结构化进度输出示例](docs/PROGRESS.md)。

## 任务结束邮件

每台服务器只需配置一次 SMTP，即可在受管任务成功、失败或取消时收到邮件。邮件由服务器上的 Worker 发送，控制端离线也能收到，已有任务 JSON 无需修改。

```bash
gpuops notify configure smtp.json --server gpu-server --json
gpuops notify test --server gpu-server --json
```

SMTP 配置示例、状态查询和关闭方法见[任务结束邮件文档](docs/NOTIFICATIONS.md)。

如果某个任务只希望在后续分析完成后发人类邮件，可先运行 `gpuops submit job.json --email off --json`，再在跟进登记中选择 `analysis_complete`。

## 回到原聊天继续分析（实验性）

用 `gpuops watch baseline-01 candidate-01 --json` 一次查看多个作业的状态和分卡。
需要在状态变化时采取行动，可加 [`--until-change`](docs/CLI_CONTRACT.md#observe-selected-jobs)。
只关心最终结果时用 `wait`。

每组实验只选一种等待方式。如果 Agent 会自行等待，或已有后台任务、Trigger 能让原聊天继续分析，就跳过 Follow-up。否则，在支持的原聊天里登记一次，把等待交给 GPUOps。默认使用 `all_terminal`，整组结束后只发一条消息。单个任务也用同一个登记命令。

如果后台命令退出时能唤回当前聊天，用一条命令等整组作业结束。只有明确需要限时时才加 `--timeout`。客户端仍可能终止后台命令，长任务可选用持久 Trigger 或 Follow-up。

```bash
gpuops wait baseline-01 candidate-01 --json
```

默认等到全部结束。超时退出码为 124，可以用原作业编号继续等待。加 `--fail-fast` 会在发现失败或取消时提前返回。处理过这次失败后，去掉该参数再等原组，避免同一个失败再次触发。如果只续等 `pending_run_ids`，最终汇报前用原始编号查齐整组，保留先前失败的记录。中断等待不会取消训练。整组尚未结束时，默认仅保留作业标识、状态、退出码和需要处理的异常。需要中途查看完整记录时加 `--full`。

接手已有作业时，用 `gpuops followup list --run-id baseline-01 --json` 查本地跟进，再确认聊天里的后台任务。

登记的实验结束后，GPUOps 可以回到原来的 Codex Desktop、Claude Code Desktop、Antigravity 或 [Orca 聊天](docs/FOLLOWUPS.md#orca-chats)。在 Orca 结构化对话里，GPUOps 自动识别外层会话，由 Mac 上已配置的 `orca-chat` 适配器投递消息。原聊天沿用已有上下文，读取保存的结果，完成约定的分析，并在原聊天里汇报。

在 Mac 的原聊天里执行 `gpuops followup register --batch BATCH_ID --json`，也可以用 `gpuops followup register --run-id A --run-id B --json` 逐个指定作业。可加 `--action TEXT` 说明要做的分析。`armed: true` 表示后台已接手等待，可以结束当前轮次。若为 false，先看事件状态和 `background_error`。

如需邮件、额外上下文或逐作业通知，编辑 [JSON 示例](examples/followup.example.json) 后登记。

```bash
gpuops followup register examples/followup.example.json --json
```

GPUOps 会自动识别客户端和会话，文件里不需要写 `target`。任务可以分布在不同服务器上。`per_job` 在每个成员成功、失败或取消时分别产生一个事件；`all_terminal` 等全部成员结束后产生一个汇总事件。回到聊天和人类邮件（`none`、`terminal`、`analysis_complete`）分别选择。聊天通知只含状态计数和签收命令。首次签收返回登记的任务和关键结果，完整背景和原始成员可用 `gpuops followup show EVENT_ID --json` 查看。

已验证的客户端版本、接收与完成确认、邮件配置和外部适配器见[跟进文档](docs/FOLLOWUPS.md)。

## Mac 上的 Worker 和磁盘提醒

启用提醒后，GPUOps 状态目录所在分区可用空间低于 512 MiB 时会告警一次，恢复到 1 GiB 后才会再次提醒。磁盘写满时，监督进程会继续读取训练输出，空间恢复后重试写入。期间可能丢失部分控制台日志，作业结束后可查看 `job.console_incomplete`。

运行中的作业声明了 `output_disk` 时，Mac 连续 5 次检查发现空间不足才提醒，避免正常写临时文件时反复告警。输出目录不可用时首次发现就提醒。Web 作业详情可查看剩余空间和合计需求。

Worker 停止时发一次桌面通知，恢复就绪后再发一次；SSH 暂时不通只记为状态未知，不发送停止通知。启用桌面通知，并复用任务结束邮件的 SMTP 配置来接收邮件：

```bash
gpuops alerts enable --email-config smtp.json
gpuops alerts test --json
gpuops alerts status --json
```

桌面通知和邮件分别记录投递结果，失败的渠道在后续检查中重试；如果尚未发出停止邮件 Worker 就已恢复，不再补发过期告警。只需桌面通知时运行 `gpuops alerts enable --no-email`；`gpuops alerts disable` 关闭两种提醒，保留邮箱配置供下次启用。详见 [Worker 提醒邮件](docs/NOTIFICATIONS.md#worker-alert-email-on-macos)。

## 后台检查器

Worker 提醒和聊天跟进共用一个 macOS 后台检查器。任一功能有待处理工作时，它每 60 秒运行一轮，每轮把同一台服务器的查询合并为一次 SSH 调用；两者都不需要时自动卸载。检查器在你登录后运行，Mac 需要保持唤醒并能访问服务器。

`gpuops background status --json` 显示功能开关、上一轮耗时、SSH 次数和错误。`gpuops alerts disable` 和 `gpuops followup disable` 分别暂停各自的功能，互不影响。

## 运行边界与维护

GPUOps 在每台服务器的同一个可信 Unix 账户内协调任务。其他用户的 GPU 进程会阻止独占作业使用该卡。共享作业按外部进程的实占显存计算剩余预算，满足申请时可以同卡运行。资源租约只协调该账户下的 GPUOps 作业，无法阻止其他用户或绕过 GPUOps 的程序占用显卡。取消操作只会向身份确认过的受管进程发送信号。

分配前会通过两次采样确认每张 GPU 满足申请，并按设备 UUID 启动实验。故障设备会自动重试检测，恢复后重新参与分配。GPU 状态统一来自 Worker 的共享采样，重复查询不会额外启动探测。

Worker 不需要 Docker、`sudo`、systemd 或服务器端 HTTP 服务。服务器重启后需要运行 `gpuops fleet start --json`；停止 Worker 时，已启动的实验会继续运行。每台服务器上，GPUOps 自有的安装文件、缓存、持久化状态和日志合计不超过 1 GiB；实验输出和数据集不计入其中。

控制端、服务器 CLI 和运行中的 Worker 需要使用同一个发布版本。遇到 `version_mismatch` 先确认哪端较旧。控制端较旧时先更新控制端，版本一致后继续等原来的作业。升级已注册的旧服务器时，从新版控制端执行以下命令。

```bash
gpuops deploy install --server gpu-server --json
gpuops deploy status --server gpu-server --json
```

更新所有已登记服务器时，`gpuops deploy install --json` 只构建一次安装包，逐台返回结果。控制端更新后，用 `gpuops skill install --json` 同步本机 Agent 指南。

其他维护命令包括 `gpuops deploy rollback|uninstall` 和 `gpuops fleet start|stop|status`。受管任务全部结束后，可移除服务器：

```bash
gpuops server remove gpu-server --json
```

移除操作会停止 Worker 并删除本地注册信息，保留远端安装、历史记录和实验数据；存在活动任务时会拒绝移除。部署和回滚的详细说明见[远端 Worker 文档](docs/REMOTE_WORKER.md)。

## 文档与开发

以下深入文档目前主要使用英文：

- [Agent 使用指南](docs/AGENT_GUIDE.md)与 [CLI 接口约定](docs/CLI_CONTRACT.md)
- [项目架构](docs/ARCHITECTURE.md)与 [远端 Worker 运维](docs/REMOTE_WORKER.md)
- [当前状态、路线图与验收流程](docs/ROADMAP.md)
- [发布验收记录](docs/VALIDATION.md)：CI 覆盖、真实服务器检查及验证范围
- [贡献指南](CONTRIBUTING.md)与[更新日志](CHANGELOG.md)

运行与 CI 相同的检查，然后构建 wheel：

```bash
uv sync --all-extras --frozen
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest
node --test tests/test_web_polling.cjs
uv build --wheel
```

前端轮询测试需要 Node.js 22+。Linux 进程测试使用模拟 GPU 数据，无需物理 GPU。

GPUOps 采用 [MIT 许可证](LICENSE)。
