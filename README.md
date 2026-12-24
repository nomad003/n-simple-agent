# ai-agent-runtime-next

从零搭建的 Python 3.11+ Agent 运行时。与 `ai-agent-runtime` 独立，内核和宿主都不导入旧项目。第 10 步：提供可复现的离线基准与新旧行为对照。内核、离线 CLI、基准工具和基础测试只需标准库。

## 运行

在项目根目录执行，不需要模型、API Key 或网络：

```sh
python -m examples.demo
python -m examples.approval
python -m examples.plugins
python -m examples.session
python -m examples.context
python -m examples.chat
python -m examples.skills_memory
python -m examples.host
python -m examples.coding
python -m apps.cli --list-tools
python -m apps.cli --offline "你好"
python -m runtime_bench --checks-only
python -m unittest discover -s tests -v
```

- `examples.demo`：离线模型先请求 `length`，工具返回 `6`，第二步模型分两段输出 `字符数：` 和 `6`。
- `examples.approval`：确认是否添加一条内存笔记。输入 `y` 执行一次，其他输入或 EOF 拒绝。不会写入磁盘。
- `examples.plugins`：连续执行三次，分别观察请求插件释放、临时插件卸载和运行时关闭。
- `examples.session`：在临时文件中创建分支、暂停并关闭会话，重新打开后输入 `y` 批准，或输入 `n` 拒绝。示例退出后删除临时目录。
- `examples.context`：比较第 5 次请求的实际模型输入和会话记录，查看历史裁剪、摘要与插件资料占用的预算。
- `examples.chat`：用 Alice 的身份发起流式对话，重新打开文件会话继续提问，再验证 Bob 的上下文和历史独立。
- `examples.skills_memory`：离线模型先看技能目录，写周报时才请求正文。Alice 的新会话能召回项目名，Bob 看不到它。示例在临时目录创建 SQLite 数据库，退出后删除。
- `examples.host`：离线模型发起记忆写入，关闭宿主后在 CLI 中重新打开提案。输入 `/approve` 或 `/reject`，再输入 `/new` 和「周报项目是什么？」比较结果。用 `/quit` 退出，查看执行追踪。所有数据仅存于临时目录。
- `examples.coding`：在临时目录里演示 `read → edit → read`。输入 `/approve` 确认修改，或 `/reject` 保留原文，输入 `/quit` 后显示文件内容并清理目录，不调用真实模型。
- 未安装可选依赖时会跳过模型 HTTP 适配器和 ASGI 集成测试。完整离线回归可先安装 `python -m pip install -e ".[http,openai]"`，不需要真实凭据。

## Benchmark：离线验收与新旧对照

```sh
# 不需要旧项目；安装 wheel 后也可以用 agent-bench 代替 python -m runtime_bench
python -m runtime_bench --checks-only
python -m runtime_bench --iterations 100 --warmup 10 --repeat 3 --concurrency 8

# 可选：只传入自己信任的 agents-runtime 0.4.0 源码目录，会在子进程中执行它
python -m runtime_bench --legacy ../ai-agent-runtime --checks-only
python -m runtime_bench --legacy ../ai-agent-runtime --iterations 200 --warmup 20 --repeat 6 --concurrency 8 --json
```

- **行为**：13 项检查覆盖 Agent 流、工具回流、观察者与模型异常、取消和提前关闭，以及 Chat 最终回复、用户隔离、历史窗口、Token 预算、重启审批、防重与损坏尾行恢复。只用临时会话，不读取业务数据或模型环境配置。
- **性能**：对照直接 `AgentRuntime.stream()`，分别跑直接回复和一次工具往返。独立进程交替测量两版，报告首次导入到首轮完成、首段文本和总延迟的 p50/p95、吞吐量、独立批次的 Python 分配峰值及执行路径。每个计时批次都校验回复和实际调用次数。**不包含真实推理、网络、HTTP 或磁盘会话开销。**
- **结果**：`--json` 输出版本化报告，可用于 CI。退出码 `0` 表示新版通过且评测正常，`1` 表示新版行为不符合约定或有检查异常，`2` 表示参数、环境或计时批次无效。旧版与新约定的差异单独列出，不以耗时阈值判定成败。

本机两种 Python 版本都测得新版通过 13/13、旧版按新约定通过 10/13。详见[对照结果、适用范围与复现方法](docs/benchmarks/README.md)及对应 JSON 报告。

## Host：直接使用或嵌入

`apps.shared.open_host` 负责模型客户端、上下文预算、会话、插件与清理。CLI 和 HTTP 都调用它提供的 `ChatRuntime`，没有独立的聊天循环。安装后 `agent-chat`、`agent-http` 分别对应 `python -m apps.cli`、`python -m apps.http`；直接嵌入 `agent_runtime` 不会启动它们。

### 独立模型配置

CLI、HTTP 和 `examples.openai_chat` 共用 `Settings.load()`，不读取其他 Agent 的配置或登录信息。安装 `python -m pip install -e ".[openai]"` 后，准备以下两个 UTF-8 文件：

1. 当前工作目录的 `agent.toml`（模板：[agent.example.toml](agent.example.toml)），只选用本地 Provider 名和上游模型 ID：

```toml
[llm]
provider = "primary"
model = "your-model-id"
```

2. 当前用户的 `~/.config/ai-agent-runtime-next/providers.toml`（模板：[providers.example.toml](providers.example.toml)），Windows 下 `~` 即 `$HOME`。在本机填入服务地址和密钥，文件为明文，请限制为仅当前用户可读写。不要提交或把密钥作为命令行参数。

```toml
[providers.primary]
api = "openai-chat-completions"
api_base = "https://api.openai.com/v1"
api_key = ""  # 必填，填入该地址对应的密钥
```

可以增加 `[providers.other]`，在 `agent.toml` 切换 `provider` 和 `model`。地址和密钥只能配在同一个私有条目，项目不能改写地址或把凭据重定向到另一台服务器。支持 HTTPS 或本机 HTTP；地址不要包含 `/chat/completions`。`AGENT_PROVIDERS_FILE` 可指定其他私有文件。

```powershell
python -m apps.cli "你好"                         # 从当前目录加载 agent.toml
python -m apps.cli --config ./agent.toml --json "你好"
python -m apps.cli --offline "离线检查"            # 不打开模型配置或凭据文件
```

模型选择优先级：`--offline` → `--config 文件` → `AGENT_CONFIG` → 成组的 `LLM_*` 环境配置 → 当前目录 `agent.toml` → 离线 Echo。不会向上级目录搜索。任一非空 `LLM_MODEL`、`LLM_API_KEY` 或 `LLM_API_BASE` 会选中环境配置，缺少必填项时直接报错，不从文件补齐。显式指定的文件不存在、配置无效或缺少密钥，也不会悄悄改用其他模型。其他 `AGENT_*` 宿主设置照常生效。只在可信目录启用自动选择；嵌入时可用 `Settings.from_env()` 仅读环境变量，或直接构造 `Settings()`。

### CLI

本地 `agent-chat` 默认挂载四个编程工具，Windows 为 `read, powershell, edit, write`，其他系统用 `bash` 替代 `powershell`。这与本机 Pi 的默认工具选择一致，但由 Runtime 自己实现，不读取 Pi 的设置或扩展。**退出旧进程后重新启动即可，不必修改 `agent.toml`。**

```powershell
.\.venv\Scripts\agent-chat.exe --list-tools             # 不请求模型，可加 --json
.\.venv\Scripts\agent-chat.exe --config agent.toml      # 交互模式，输入 /tools 查看
.\.venv\Scripts\agent-chat.exe --config agent.toml --timeout 300  # 可连续等待 5 分钟无新进展
.\.venv\Scripts\agent-chat.exe --config agent.toml --auto-approve  # 本次启动的编程工具免确认
.\.venv\Scripts\agent-chat.exe --auto-approve --tools read,edit,write  # 不开放 Shell
.\.venv\Scripts\agent-chat.exe --tools read "读 README.md 的开头"
.\.venv\Scripts\agent-chat.exe --no-tools "纯聊天"
```

`--auto-approve` 仅对本次 CLI 进程中新发起的编程工具调用生效，包括交互和单次请求。它不增加工具，不自动消费旧提案，不改变记忆写入、其他插件策略或 HTTP 的审批规则。省略该参数即恢复下表默认值。**启用 Shell 时，模型可直接以当前用户权限执行任意命令，访问工作区外文件和网络。** 只在可信或隔离环境中使用；只需改文件时建议配合 `--tools read,edit,write`。

| 工具 | 参数与行为 | 本地 CLI 默认权限 |
| --- | --- | --- |
| `read` | `path`，可选 `offset`（从第 1 行开始）、`limit`。读取 UTF-8 文本，单次最多 2000 行或 50 KiB，截断提示下一次 offset。暂不发送图片。 | 工作区内普通文件直接读 |
| `powershell` / `bash` | `command`，可选 `timeout`（秒，默认 60，上限 600，仍受宿主超时限制）。每次在启动目录开启独立进程，合并标准输出与错误，保留最后 2000 行或 50 KiB。 | 只有固定的目录查询和列表命令可直接执行，其余逐次审批 |
| `edit` | `path`、`edits: [{oldText, newText}]`。所有匹配基于同一份原文，必须唯一且互不重叠；校验失败不做部分替换。 | 每次审批 |
| `write` | `path`、`content`。创建父目录，新建或完整覆盖文件。与 `edit` 一样，输出最多 4 MiB。 | 每次审批 |

- 交互启动时显示实际工具名，`/tools` 在本地查看说明，不消耗模型请求。`tool: NAME` 表示模型提出了调用，不表示已经完成。可以试问「当前目录是？」「列出当前目录」「读取 pyproject.toml 并说明项目名」。Windows 下 `(Get-Location).Path`、`Get-ChildItem -Name` 等完整命令可直接用；管道、重定向、追加命令等需审核。看到提案后核对全部参数，再输入 `/approve` 或 `/reject`。
- `--tools read,edit` 只保留指定编程工具，`--no-tools` 关闭所有模型工具。两者都不会由 Skills 或 Memory 再添加工具；已配置的只读记忆召回仍可用。`AGENT_MAX_STEPS=1` 没有后续模型步可消费工具结果，因此不提供工具。CLI 的默认工具不影响 HTTP、`open_host()` 或直接嵌入的 Agent；需要时可显式传入 `plugins=[coding_plugin(root)]`（`from plugins.coding import coding_plugin`）。
- 工作区固定为启动进程的当前目录，与 `--config` 文件路径无关。文件工具拒绝目录外路径、`..`、符号链接、Windows 连接点、硬链接、`.git`、`.agent`、`.env*` 和常见凭据文件。待审批操作不能换工作区执行。**工作区不是系统沙箱**：已批准的 Shell 命令以本机用户权限运行，能访问其他目录和网络。工作区路径和工具结果会发给模型，持久化会话也会保留调用与结果。仅在可信目录启用；敏感项目使用 `--no-tools` 或隔离环境。

```powershell
python -m apps.cli --offline                    # 交互模式，默认只在进程内保留会话
$env:AGENT_SESSION_DIR = '.agent/sessions'
$env:AGENT_TRACE_FILE = '.agent/runs.jsonl'
$r = python -m apps.cli --offline --json '你好' | ConvertFrom-Json
python -m apps.cli --offline --session $r.session_id '继续'
python -m apps.cli --offline --session $r.session_id --history
```

- 默认离线模型只回显输入，不解析指令、不主动调用工具。用 `--offline` 可忽略全部 `LLM_*` 环境配置。未指定问题时进入交互模式；`/history` 查看已提交历史及待审批提案，`/resume ID` 切换会话，`/new` 开新会话，`/quit` 退出。终端输出会转义控制字符。
- 单次调用默认流式显示，`--json` 只向标准输出写一份最终 JSON；提示和错误码写入标准错误。`--session-dir` 和 `--trace-file` 可覆盖对应环境变量。跨进程续聊和审批必须持久化会话。
- 遇到 `waiting_approval`，先核对 `pending.name` 和 `pending.arguments`。在交互模式输入 `/approve` 或 `/reject`，或在单次调用时使用 `--session ID --approve RUN_ID CALL_ID` / `--session ID --reject RUN_ID CALL_ID`。`--approve` 只批准这一次调用，与启动参数 `--auto-approve` 不同。退出或切换会话不会自动批准。

### 长报告与超时

CLI 和 HTTP 不再默认按整轮 120 秒截断。`--timeout 300`（同 `--idle-timeout 300`）表示每次等待下一条 Chat 事件最多 300 秒，不是最多生成 300 秒。新文本、下一次模型调用前的上下文统计、审批等都会重新开始计时。模型首段、推理、工具参数生成和工具执行期间若没有 Chat 事件，仍可能超时；网络心跳不算 Chat 进展。若需要总时限，另加 `--turn-timeout 1800`，两个限制先到者生效。

```powershell
# CLI：原启动命令同样可用；为长时间推理留出更多空闲时间
.\.venv\Scripts\agent-chat.exe --config agent.toml --timeout 300 --session-dir .agent/sessions
```

- 交互、单次 `--json`、HTTP JSON/SSE 和批准后的续接共用相同计时规则。每次续接重新计时，等待用户输入或审批期间不计时。CLI 参数优先于对应环境变量；均以正数秒为单位。
- 出错时 CLI 在新行显示错误，不会把已显示的预览拼成成功回复或自动重试。可用 `/history` 核对已提交的历史。要接着写，请把中断前最后几行和目标章节贴给模型；已执行的写入不会因超时撤销，请先核对结果。

### HTTP / SSE

```powershell
python -m pip install -e ".[http]"
$env:AGENT_HTTP_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
# 在继承此环境的另一个终端运行 agent-http --offline。默认监听 127.0.0.1:8110。
$base = 'http://127.0.0.1:8110'
$auth = @{Authorization = "Bearer $env:AGENT_HTTP_TOKEN"}
$r = Invoke-RestMethod "$base/chat" -Method Post -Headers $auth -ContentType 'application/json' -Body '{"prompt":"hello"}'
Invoke-RestMethod "$base/sessions/$($r.session_id)" -Headers $auth
@{prompt='again'; session_id=$r.session_id} | ConvertTo-Json -Compress | curl.exe -N -sS "$base/chat/stream" -H "Authorization: $($auth.Authorization)" -H 'Content-Type: application/json' --data-binary '@-'
```

| 路由 | 约定 |
| --- | --- |
| `GET /health` | 公开存活检查，不返回配置或业务数据。 |
| `POST /chat` | 输入 `prompt` 和可选的 `session_id`、`metadata` 对象。返回 `request_id`、`session_id`、`run_id`、`status`、`reply`、`pending`。 |
| `POST /chat/stream` | 输入同上。SSE：`started → (context / delta / approval)* → done`。每个 `data:` 是一份 JSON。`delta` 只是预览；`done` 与 `/chat` 同结构，区分完成和等待审批。 |
| `GET /sessions/{session_id}` | 当前分支的已完成用户消息、助手回复及待审提案；不返回原始工具结果或内部日志。 |
| `POST /approvals/approve` | 仅接受 `{"session_id":"…","run_id":"…","call_id":"…"}`，最后一项取自 `pending.call_id`。核对原提案并续接，返回 `/chat` 同结构的 JSON，可能再次暂停。 |
| `POST /approvals/reject` | 输入与批准相同。放弃提案，返回 `status: rejected`，不调用模型或工具。 |

- 除健康检查外都需要一个 `Authorization: Bearer …`。命令行启动时必须设置 `AGENT_HTTP_TOKEN`，它对应一个本地账号 `http`，与 CLI 的 `local` 隔离。不要把同一凭据分发给不同用户。多用户嵌入时使用 `from apps.http.server import create_app`，传 `create_app(settings, tokens={token_a: "org/alice", token_b: "org/bob"}, model=model, plugins=plugins)`，让 ASGI 服务器管理 lifespan。请求体、查询参数及 `metadata` 不能指定身份或更改权限。此服务面向本地使用；对外部署需自行配置 TLS、鉴权、限流和存储保留策略。
- POST 只接收 UTF-8 `application/json`，请求体最多 64 KiB，拒绝重复字段和未知顶层字段。本人未知会话与他人会话均为 `404`；占用中的会话、过期提案为 `409`。发送 SSE 头之前失败会返回带状态码的 JSON，例如 `{"error":"session_not_found"}`；开始后执行失败以 `error` 结束，不再发送 `done`。不会向客户端返回原始异常。
- 每帧发送完成后才继续拉取事件。客户端断开或超时会关闭上游流并释放会话。断线不代表已提交的回复或外部写入被撤销；结果不明时先查询会话，不要自动重放。

### 共享配置与追踪

| 环境变量 | 默认行为 |
| --- | --- |
| `AGENT_CONFIG` / `AGENT_PROVIDERS_FILE` | 分别指定模型选择文件和私有 Provider 文件。CLI 和 HTTP 都支持 `--config`。 |
| `LLM_MODEL` / `LLM_API_KEY` / `LLM_API_BASE` | 不使用配置文件时可直接提供模型名和密钥，默认地址 `https://api.openai.com/v1`。没有配置时使用 Echo。 |
| `AGENT_SESSION_DIR` | 不设置则使用进程内会话，不自动淘汰。设置后按用户分目录保存 JSONL。 |
| `AGENT_CONTEXT_TURNS` / `AGENT_MAX_INPUT_TOKENS` | 默认不限制候选历史轮数，`0` 不带历史。每步估算输入上限默认 119808，超限时按轮裁剪、尝试本地摘录。请根据模型窗口扣除预留输出和误差后设定。 |
| `AGENT_MAX_STEPS` | 默认每轮至多 8 次模型调用。 |
| `AGENT_TIMEOUT` | 默认 120 秒。等待下一条 Chat 事件、上游网络 I/O、HTTP 读取请求体、单次响应写入、历史查询和拒绝操作分别受限。CLI 可传 `--timeout`。 |
| `AGENT_TURN_TIMEOUT` | 默认不设整轮总时限。设置后从本次 Chat 请求开始计时，不随输出刷新；CLI 可传 `--turn-timeout`。 |
| `AGENT_SKILLS_DIR` | 默认关闭。设置后只从指定可信目录发现技能。 |
| `AGENT_MEMORY_DB` / `AGENT_MEMORY_WRITES` | 默认关闭。指定 SQLite 文件后按用户只读召回；另设 `true` 才启用逐次审批的写入和删除。 |
| `AGENT_TRACE_FILE` | 默认关闭。设置为独立 JSONL 路径，不能位于会话目录中或与记忆数据库同名。 |

```python
import asyncio
from pathlib import Path
from agent_runtime import ChatRequest
from apps.shared import Settings, open_host


async def main():
    settings = Settings(trace_file=Path(".agent/runs.jsonl"))
    async with open_host(settings) as host:  # 也可以传 model=、plugins= 注入自己的实现
        result = await host.chat.run(ChatRequest("你好"), user_id="alice")
        print(result.reply)
    if host.telemetry is not None:
        print(host.telemetry.metrics)  # 正常退出宿主时排空队列


asyncio.run(main())
```

`plugins.telemetry.JsonlTelemetry` 只订阅事件。每对 `RunStarted` / `RunEnded` 生成一行，包含关联 ID、状态、耗时、首段增量延迟、字数、工具与审批事件计数、估算输入量。不存用户 ID、正文、metadata、工具名、调用参数或错误详情。暂停与续接沿用 `run_id`，各有独立 `request_id`；查看历史和直接拒绝不启动 Agent，不产生执行行。写入由后台任务处理，队列默认 256 行，队满计入 `dropped`，落盘失败计入 `write_errors`，不改变执行结果。追踪可能缺失，不是审批凭证或会话恢复依据；关联 ID 仍需保护。

## Skills 和 Memory：可选的外部插件

`agent_runtime/plugins/` 只提供插件机制；仓库顶层 `plugins/` 实现具体能力。它们随 wheel 发布，但不会自动导入、扫描目录、读取用户资料或创建数据库。以下是从源码目录运行的组合示例，安装后请把技能目录换成宿主自己的路径。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import AgentRuntime, ChatRequest, ChatRuntime
from examples.skills_memory import DemoModel
from plugins.memory import MemoryStore, memory_plugin
from plugins.skills import SkillCatalog, skills_plugin


async def main(path):
    # 宿主启动时准备可信目录和私有存储。真实项目可使用持久路径。
    skills = skills_plugin(SkillCatalog("examples/skills"))
    store = MemoryStore(path)
    await store.remember("alice", "周报项目", "云雀")

    def plugins_for(ctx):
        # 身份来自宿主。不要用请求的 metadata，也不要把 Alice 的插件挂到共享 Agent 上。
        return (memory_plugin(store, user_id=ctx.user_id),)

    async with AgentRuntime(DemoModel(), plugins=[skills]) as agent:
        chat = ChatRuntime(agent, request_plugins=plugins_for)
        for user in ("alice", "bob"):
            result = await chat.run(ChatRequest("写周报：接口联调已完成"), user_id=user)
            print(user, result.reply)


with TemporaryDirectory() as directory:
    asyncio.run(main(Path(directory) / "memory.sqlite3"))
```

### Skills：目录与正文分开

- `SkillCatalog(root, *more_roots)` 只递归扫描显式指定的可信目录中的 `SKILL.md`，忽略隐藏子目录、链接和 `disable-model-invocation: true` 的技能。目录按名称排序；重复名称或无效的必填字段抛 `SkillError`。修改元数据后重建目录并重新挂载插件。
- 文件必须是 UTF-8，开头用 `---` 包围 `name` 和 `description`。名称为小写字母、数字及分隔用的单连字符，最长 64 个字符；描述最长 1024 个字符。支持普通文本、单/双引号和 `>`、`|` 等简单多行描述，不是完整 YAML 解析器。头部上限 8 KiB，整份文档上限 128 KiB。示例：[status-report/SKILL.md](examples/skills/status-report/SKILL.md)。
- `skills_plugin(catalog)` 只把名称、描述作为 `ContextNote` 提供；`load_skill` 的参数 schema 只接受已登记名称，例如 `{"name":"status-report"}`，不接受路径。只有模型选择该工具且通过现有权限管道，才读取完整 Markdown。它作为普通 `ToolResult` 返回，受上下文预算约束，启用 Session 时会进入工具历史。不会执行脚本，`allowed-tools` 等字段不能增加权限。

### Memory：跨会话、按用户隔离

- `MemoryStore(path)` 使用标准库 SQLite，`await store.remember(user_id, key, value)` 按用户和键新增或替换一条事实，`await store.forget(user_id, key)` 删除该条记录，`await store.search(user_id, query, limit=3)` 返回匹配结果。键和值分别最多 128 和 1024 个字符。普通聊天不会被自动写成长期记忆。
- `memory_plugin(store, user_id=ctx.user_id)` 默认只读。每次模型调用根据**当前用户问题**检索该用户的记录，中文按相邻双字、英文按归一化单词匹配，优先匹配键，再匹配值。默认最多 3 条，可设置 `limit=1..20`。无命中不注入；SQLite 读取失败仅记录错误类型。适合小型本地记忆库，不是向量检索。
- 召回结果和技能目录都是可裁剪的参考资料，不是 `SystemMessage`，默认优先级分别为 5 和 10。记忆条目不会直接写入会话；模型回复或工具调用中仍可能出现相关内容。
- 需要让模型提议修改时，宿主显式设置 `allow_writes=True`，才会注册 `memory_save(key, value)` 和 `memory_forget(key)`。两者都要求批准，未提供审批器时复用下文的 Chat 暂停与续接机制。续接时需重新提供相同用户、数据库路径和写入工具。工具参数不能指定用户、路径或审批决定。写入错误会向调用方抛出；取消不能撤销已提交的写入。
- 数据库和 Session 日志均为明文，宿主应使用私有目录并隔离租户。删除记忆只影响后续召回，不会清除旧会话、审批记录或外部备份。

## Chat：在 Agent 上组织多轮请求

`ChatRuntime` 只负责选择用户的会话、组装请求插件和投影输出。它借用宿主创建的 `AgentRuntime`，不会关闭它，不需要 HTTP 服务，也没有另一套状态机。单次执行或直接操作 `Session` 仍可只用 Agent。

```python
import asyncio
from contextlib import aclosing
from agent_runtime import AgentRuntime, ChatRequest, ChatResponse, ChatRuntime, TextDelta
from examples.chat import DemoModel, plugins_for


async def main():
    async with AgentRuntime(DemoModel()) as agent:
        chat = ChatRuntime(agent, request_plugins=plugins_for)
        first = await chat.run(ChatRequest("今天评审设计。"), user_id="alice")
        print(first.reply)

        follow = ChatRequest("还记得第一条消息吗？", session_id=first.session_id)
        async with aclosing(chat.stream(follow, user_id="alice")) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
                elif isinstance(event, ChatResponse):
                    print()
                    print("状态：", event.status)


asyncio.run(main())
```

- **身份与历史**：`user_id=` 必须来自宿主已认证的身份，不应从客户端请求体转发。多租户宿主应传入包含租户范围的唯一主体 ID。`ChatRequest(prompt, session_id=None, metadata=...)` 只接受当前输入，不接受用户身份、历史消息、工具、权限或系统提示。`metadata` 是不可信的只读 JSON 快照，默认不传给模型，不写入日志。
- **会话选择**：省略 `session_id` 会创建新会话，后续传入返回的 ID 才续聊。未知 ID 和其他用户的 ID 都抛 `ChatSessionNotFound`，不会按客户端 ID 新建。并发占用同一会话抛 `SessionConflict`，不同会话可同时运行。
- **存储**：默认 `ChatSessions()` 在当前实例内保存会话，不自动淘汰。需要跨重启时传 `ChatRuntime(agent, sessions=ChatSessions(directory, context_turns=10))`。宿主提供可信的私有根目录；每个用户使用独立子目录，每次请求独占打开对应 JSONL 并校验文件头。目录分隔并不代替身份验证或文件系统权限。管理分支或读取历史时，使用 `async with chat.sessions.open(user_id, session_id) as session:`，不要持有同一个会话再发起对话。
- **插件**：`request_plugins(ctx: ChatContext)` 可同步或异步，接收 `request_id`、`user_id`、已解析的 `session_id`、`branch` 和原始 `request`。执行顺序是 Agent 已有插件 → 工厂返回的插件 → `chat.run/stream(..., plugins=...)` 的本次插件。权限策略仍由 Agent 执行。不要根据不可信 `metadata` 授予权限或提升为系统指令。
- **结果**：`chat.run()` 直接收集 `chat.stream()` 最后一项。流以 `ChatStarted` 开始，按需转发 `TextDelta`、`ContextPrepared` 和 `ToolApprovalRequested`，最后在释放请求插件及会话锁后返回一个 `ChatResponse`。`reply` 只取已提交的 `Reply`，不要将其再次拼接到预览上。原始工具结果和历史不会作为 Chat 事件转发；审批通知仍含待确认参数，宿主对外展示前要做访问控制和脱敏。执行失败原样抛出异常，不伪造成功响应；提前退出请用 `aclosing`。

### Chat 审批续接

没有配置 Agent 审批器且调用需要确认时，`response.status == "waiting_approval"`，`response.reply` 为空，`response.pending` 保存待确认的只读快照。`response.resume_request()` 生成只含 `session_id`、`run_id`、`call_id` 的 `ChatResume`，不会直接授权。

```python
selector = response.resume_request()
# agent_plugins 应包含原工具及策略插件。confirm 是宿主提供的真实审批函数。
async with AgentRuntime(model, plugins=agent_plugins, approve_tool=confirm) as agent:
    reviewer = ChatRuntime(agent, sessions=chat.sessions, request_plugins=plugins_for)
    result = await reviewer.run(selector, user_id=authenticated_user_id)

# 如果决定放弃，则用以下操作代替上面的续接，不调用模型、插件或工具：
# await chat.reject(selector, user_id=authenticated_user_id)
```

每次请求有新的 `request_id`，审批续接仍使用原 `run_id`。Chat 只从当前用户会话读取原提案，过期或不匹配的 ID 在调用插件工厂前就会被拒绝。实际权限校验和宿主确认复用 Agent；没有审批器时续接仍是等待状态。请求级插件必须在续接时重新提供。

## 一个循环，两种消费方式

```python
import asyncio
from contextlib import aclosing
from agent_runtime import AgentRuntime, MessageAdded, Reply, TextDelta
from examples.demo import DemoModel

runtime = AgentRuntime(DemoModel())

async def main():
    # 只要最终结果：run() 消费 stream()，不是另一套工作流。
    reply = await runtime.run("第一条请求")
    print(reply.text)

    # 需要增量：这是另一次独立执行，无需再调用 run() 获取答案。
    final_reply = None
    async with aclosing(runtime.stream("第二条请求")) as events:
        async for event in events:
            if isinstance(event, TextDelta):
                print(event.text, end="", flush=True)
            elif isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                final_reply = event.message  # 保存完整答案，不要再拼一次
    return final_reply

asyncio.run(main())
```

- `StreamingModel.stream(messages, tools)` 返回异步迭代器。每步输出 `TextChunk* → (Reply | ToolCall) → EOF`。只有流正常结束、资源释放且终态唯一时才接纳该动作。缺失终态、多余数据或无效输出会触发 `ModelProtocolError`。不重试、不自动改调 `complete()`。
- 兼容第 01 步仅提供 `Model.complete()` 的模型，不伪造增量；两种接口同时存在时优先使用流式接口。
- `TextDelta(run_id, step, text)` 是第 `step` 步（从 1 开始）的临时预览，不进入消息历史。工具调用前也可能有预览。最终答案只认 `MessageAdded(Reply)`，不拼接所有步骤的增量。
- 流按需拉取，不启动后台生产任务。插件与调用端依次看到相同的事件。失败时发送 `RunEnded(failed, error_type)`，继续迭代会抛出原异常。任务取消原样传播；提前退出请用 `aclosing`，已启动的流会关闭上游并通知插件，已交付最终回复则仍记为完成。关闭不能撤销已经执行的工具。

## Context：决定本次模型调用能看到什么

`Session` 保留原始记录。`ContextBuilder` 在**每次调用模型前**重新组装一份只读输入，普通模型、流式模型和工具执行后的下一步走同一条路径。未配置 `budget` 时，不裁剪、不执行摘要、不额外发送预算事件。

```python
import asyncio
from agent_runtime import (
    AgentRuntime, ContextBudget, ContextBuilder, ContextNote, ContextPrepared,
    Plugin, Session, SystemMessage, extractive_summary,
)
from examples.context import PreviewModel


async def main():
    context = ContextBuilder(
        system=(SystemMessage("用中文简洁回答。"),),
        budget=ContextBudget(
            window_tokens=8192,
            reserved_output_tokens=1024,
            safety_margin_tokens=256,
            max_tool_result_tokens=512,
            max_summary_tokens=256,
        ),
        summarize=extractive_summary,
    )
    # 只给这次请求提供参考资料，不能替换系统指令、工具定义或用户消息。
    reference = Plugin("project", before_model=lambda _: ContextNote("项目名：云雀", priority=5))
    async with AgentRuntime(PreviewModel(), context=context) as agent:
        async for event in agent.stream("汇总进展", session=Session(), plugins=[reference]):
            if isinstance(event, ContextPrepared):
                print(event.input_tokens, event.input_limit, event.dropped_turns)


asyncio.run(main())
```

**预算和优先级**

1. 输入上限为 `window_tokens - reserved_output_tokens - safety_margin_tokens`。上例可用 **6912**。内置 `estimate_tokens` 按 UTF-8 字节数除以 3 向上取整，每条消息或工具定义另计 4 个单位。名称、描述、参数 schema、调用 ID、调用参数和参考资料标签均计入。可传入同步 `count_tokens(text) -> int` 替换文本计数。这里是输入估算，不是服务商实际用量；预留输出空间不会设置服务商生成长度。
2. 保留宿主与插件的 `SystemMessage`、本步可见的工具定义、当前请求和当前轮所有调用及结果配对。`max_tool_result_tokens` 可限制每条结果正文；仍超限时先缩短当前轮较早的结果，用 `…` 明示。调用 ID、参数和用户输入不截断。如果还是放不下，抛出 `ContextOverflow`，不发起该次模型请求。不会撤销已执行的工具。
3. 能放下时优先保护最近一个完整历史轮次。其余空间按 `ContextNote.priority` 从高到低接纳可放下的参考资料，同优先级按注册顺序。之后从近到远保留连续的完整轮次，不跳过中间轮次，不拆散 `ToolCall` / `ToolResult`。`Session(context_turns=N)` 在此之前已限定候选历史，不会从其他分支或窗口外取资料。
4. 只有历史需要裁剪且配置了 `summarize` 才会尝试摘要。`extractive_summary` 是本地摘录，不发网络请求，不摘录工具参数和结果。也可传入同步或异步 `summarize(omitted_messages, max_tokens) -> str | None`。输入是预留摘要空间后被移除的完整历史，工具正文受单条上限约束。`max_summary_tokens` 包含标签，`0` 禁用。摘要返回空值、没有可用空间或执行异常时，回退到不带摘要的最长历史后缀；取消继续传播，非法返回类型会报错。
5. `ContextPrepared` 是调用模型前的只读统计事件，含 `step`、估算用量、工具定义开销、保留和省略的轮数、未选资料数、缩短的结果数、摘要开销和失败标记，不含正文。可通过 `ctx.on(ContextPrepared, handler)` 订阅。`await context.build(ModelContext(...))` 也可直接预览 `ContextPlan`，不执行模型或工具。

系统指令与参考资料分开：`ContextNote` 和摘要在 OpenAI 适配器中作为带参考标记的 `user` 内容发送，不提升为 `system`。这不是安全沙箱。摘要、参考资料和缩短的工具结果都是临时投影；插件钩子看到的是裁剪前的只读窗口，日志、原始工具结果和审批参数不变。

## Session：把完整记录和模型输入分开

不传 `session` 时，每次请求仍然独立。传入同一个 `Session()` 即可连续对话；需要跨进程保存时，用 `async with Session.open(path)` 代替。`run` 和 `stream` 都支持 `session=`，不需要挂载日志插件。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from agent_runtime import AgentRuntime, Session
from examples.session import LocalModel


async def main(path):
    async with Session.open(path, context_turns=2) as s, AgentRuntime(LocalModel()) as agent:
        await agent.run("方案 A", session=s)
        base = s.head
        await agent.run("继续完善 A", session=s)
        await s.fork("alternative", from_turn=base)
        await agent.run("改试方案 B", session=s)
        print(s.branch, s.history)  # 共同起点 + B，不含「继续完善 A」
        await s.checkout("main")
        print(s.branches)          # 分支名 → 最后一个已完成的 run_id

    async with Session.open(path) as restored:
        print(restored.branch, restored.history)  # main，保留原方案 A
        await restored.rewind(base)               # 仅移动 main 的指针


with TemporaryDirectory() as directory:
    asyncio.run(main(Path(directory) / "demo.jsonl"))
```

| 视图 / 操作 | 语义 |
| --- | --- |
| `session_id`、`entries` | 稳定会话 ID 与只读日志；包含所有分支、不完整尝试和分支操作。 |
| `turns[run_id]` | 一轮的父节点、消息和状态。只有 `completed` 会推进分支头。 |
| `history` | 当前分支从根到头的已完成消息，不包含失败草稿、`TextDelta`、临时系统提示或审批通知。 |
| `context` | 送入 `ContextBuilder` 的候选历史。`context_turns=N` 只取最近 N 个完整轮次，不拆工具调用和结果；`0` 不带历史，默认不截断。重新打开时可以改变此设置，不改日志。 |
| `await s.fork(name, from_turn=...)` | 创建并切换分支。默认从当前头开始，也能从任一已完成轮次重新建立分支。 |
| `await s.checkout(name)` / `await s.rewind(run_id)` | 切换已有分支 / 回到当前分支的祖先；`rewind(None)` 回到空根。不会物理删除历史或撤销外部操作。 |

### 等待审批和重启

传入会话且没有 `approve_tool` 时，需要审批的工具会暂停：`run()` 返回 `PendingApproval`，`stream()` 发出 `ToolApprovalRequested` 后以 `RunEnded(status="waiting_approval")` 结束。**暂停不等于授权。** 文件重放不会调用模型、工具或插件。用相同的工具及策略重新组装 Runtime，再显式续接：

```python
async with Session.open(path) as session:
    pending = session.pending
    if pending is not None:
        # confirm 由宿主实现，展示实际工具与参数，只有明确的 True 才能执行。
        async with AgentRuntime(model, plugins=plugins, approve_tool=confirm) as runtime:
            result = await runtime.run(pending, session=session)
        # 若只想放弃，可改为 await session.reject(pending)，无需启动 Runtime。
```

续接沿用原 `run_id`、已用步数和调用 ID，重新检查日志中的工具名、参数、`ToolSpec`、`Tool.version` 和当前权限策略。工具实现语义改变时，宿主应递增 `version`（默认 `"1"`）。不能用新参数替换原提案，不能复用已消费的审批。等待期间不能插入新轮次或移动分支；取消等待会保留尚未消费的提案。完整示例见 [examples/session.py](examples/session.py)。

### 持久化与故障边界

- 一个会话一个 UTF-8 JSONL 文件，版本为 `v=1`。每条事实先校验，再追加并 `fsync`，最后应用到内存。最终回复和分支头由一条 `turn.completed` 同时提交，之后才交付 `MessageAdded(Reply)`。普通事件订阅者不参与提交。
- `approval.requested` 先于审批通知写入，`approval.claimed` 或 `tool.started` 先于实际调用写入。重启时，只有未消费的审批可继续。其他未完成轮次记为 `interrupted`，不会自动重试。执行标记和外部操作不是同一个事务，**不保证外部副作用恰好一次**；结果不明时须由宿主核对，工具自行处理幂等性。
- 打开时验证版本、连续序号和状态转换。有效日志后的残缺尾行会截断；完整但缺换行的记录保留并补齐换行。完整行损坏或非法转换抛 `SessionCorrupt`。写入异常或写入中取消后，不复用可能失真的会话，应关闭并重新打开。
- 面向单事件循环和本地文件系统。同一文件独占打开，同一会话同时只允许一个写操作，冲突抛 `SessionConflict`。请在文件作用域内消费完或显式关闭流。日志明文包含消息、工具参数和结果；路径、访问控制与保留策略由宿主管理，不要加载不可信的文件。

## 插件：生命周期与行为边界

插件声明保持不可变。`Plugin.setup(ctx)` 可以是同步或异步函数，只在激活时执行。资源获取成功后立即用 `ctx.on_close(...)` 登记同步或异步清理，`setup` 返回 `None`。工具与权限策略仍在 `Plugin` 构造时声明，因此 `tool_specs()` 不会打开资源。

```python
import asyncio
from agent_runtime import AgentRuntime, Plugin, PluginContext, RunEnded, SystemMessage
from examples.plugins import PreviewModel


def audit(ctx: PluginContext) -> None:
    ctx.on(RunEnded, lambda end: print(end.status))
    ctx.on_close(lambda: print("审计已关闭"))


async def main():
    base = Plugin("audit", setup=audit)
    style = Plugin("style", before_model=lambda _: SystemMessage("用中文。"))
    brief = Plugin("brief", before_model=lambda _: SystemMessage("只给结论。"))
    async with AgentRuntime(PreviewModel(), plugins=[base]) as runtime:
        async with runtime.mount(style):
            print((await runtime.run("A", plugins=[brief])).text)  # 中文 + 只给结论
            print((await runtime.run("B")).text)                   # 仅中文
        print((await runtime.run("C")).text)                       # 无附加上下文


asyncio.run(main())
```

| 挂载方式 | 生效范围 | 释放时机 |
| --- | --- | --- |
| `AgentRuntime(..., plugins=[...])` | 当前实例；进入 `async with` 或首次执行、挂载时初始化一次 | `async with` 退出或 `await runtime.aclose()` |
| `async with runtime.mount(plugin)` | 挂载成功后新启动的**所有**请求，含并发请求 | 退出即对新请求不可见，正在使用的运行结束后才释放资源 |
| `run/stream(..., plugins=[...])` | 仅当次调用，`ctx.run_id` 为本次 ID；共享插件为 `None` | 流结束、失败、取消或显式 `aclose()` 时 |

- **顺序与隔离**：在同一事件循环内，先构造器插件，再按挂载生效顺序，最后是请求插件。流在首次拉取时开始激活，已固定的工具、策略、订阅和钩子不随卸载改变。共享状态由插件自行保证并发安全；每次请求的独立状态可放在请求插件的 `setup` 闭包里。
- **只读观察**：`ctx.on(RunEnded, handler)` 仅接收指定类型。原有 `Plugin.on_event` 仍接收全部事件。同步、按注册顺序执行，返回值无效，异常记录后继续；慢 I/O 应自行排队。监听、钩子和释放回调只能在 `setup` 期间注册，随作用域自动注销。
- **模型前置钩子**：`Plugin.before_model` 或 `ctx.before_model(hook)` 可同步或异步。每次调用模型前，所有钩子依次收到同一份只读 `ModelContext(run_id, step, messages, tools)`，只允许返回可信的 `SystemMessage`、可舍弃的 `ContextNote` 或 `None`。系统指令按注册顺序放在前面，参考资料按优先级选择，两者都不进入 `MessageAdded`，也不累加到下步历史。钩子异常或返回非法值会在调用模型前终止运行。工具权限和审批仍走独立管道。
- **资源与失败**：初始化失败会逆序清理本次已登记的资源，不产生 `RunStarted`。不要在运行时插件初始化期间重入同一个 Runtime。运行结束时先通知监听者，再逆序释放请求资源，最后向消费端交付 `RunEnded`。普通清理异常记录后继续，不覆盖业务结果。关闭 Runtime 幂等，拒绝新请求，不强行取消已开始的流；宿主仍须消费完或关闭这些流。共享插件有资源时请使用 `async with` 或在 `finally` 中调用 `aclose()`。

## 工具接入

`ToolSpec` 只描述模型能看到的名称、说明和参数。`Tool` 绑定执行函数和最低权限要求；`Plugin` 提供工具或附加策略。`runtime.tool_specs(plugins=...)` 可预览本次可见的定义，不返回执行函数。模型即使猜中一个隐藏的工具名，也不能绕过执行检查。

```python
from agent_runtime import AgentRuntime, Plugin, Tool, ToolArguments, ToolPermission, ToolSpec

async def repeat(args: ToolArguments) -> str:
    return args["text"] * args["times"]

spec = ToolSpec("repeat", "重复文本", parameters={
    "type": "object",
    "properties": {
        "text": {"type": "string", "maxLength": 80},
        "times": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["text", "times"],
})
text_tools = Plugin("text", tools=(Tool(spec, repeat),))

def limit(call):
    if call.name == "repeat" and call.arguments["times"] > 3:
        return ToolPermission.REQUIRE_APPROVAL
    return ToolPermission.ALLOW

# model 和 confirm 由宿主提供。完整的可运行示例见 examples/approval.py。
def build_runtime(model, confirm):
    return AgentRuntime(model, plugins=[text_tools, Plugin("limit", tool_policy=limit)],
                        approve_tool=confirm)
```

模型返回 `ToolCall("c1", "repeat", arguments={"text": "好", "times": 2})`。参数在创建调用时递归复制为只读映射和元组。校验、策略、审批、执行使用同一份快照。需要可序列化的独立副本时用 `call.arguments_dict()` 或 `spec.json_schema()`。

- **参数规则**：根节点为 `object`，支持嵌套 `properties`、`required`、`array` + `items`、`string`、`integer`、`number`、`boolean`、`null`、标量 `enum`、`description`，以及 `minimum/maximum`、`minLength/maxLength`、`minItems/maxItems`。每层对象都禁止额外字段；不做类型强转，不把布尔值当整数。不支持的 JSON Schema 关键字在定义时即报错，不会静默放过。
- **旧工具**：不传 `parameters` 时仍按 `{"argument": "文本"}` 传输，`ToolCall("c1", "length", "abc")` 与 `call.argument` 仍可用，执行函数接收 `str`。显式传入 `parameters={"type": "object"}` 表示无参数工具，执行函数收到空映射。

### 权限与审批

```text
完整 ToolCall → 预算/去重/查找 → 参数校验 → MessageAdded(ToolCall)
  → 工具权限 + 插件策略 → 拒绝 / 等待宿主确认 / 允许
  → 检查取消 → 执行一次 → MessageAdded(ToolResult) → 下一次模型调用
```

1. `Tool.permission` 默认 `ALLOW`，用于已信任的低风险工具。写入类工具应显式指定 `permission=ToolPermission.REQUIRE_APPROVAL`。静态 `DENY` 不向模型暴露，运行时也拒绝执行。
2. `Plugin.tool_policy(call)` 可同步或异步，按注册顺序检查，`DENY > REQUIRE_APPROVAL > ALLOW`。任何策略只能收紧权限，遇到拒绝即停止。策略异常或返回值类型错误时不执行。动态策略在参数校验后运行，不改变工具发现结果。
3. 需要审批时先发出只读 `ToolApprovalRequested(run_id, call)`，下次拉取才调用宿主的 `approve_tool(request)`。只有明确返回 `True` 才能执行；监听器的返回值无效。拒绝抛出 `ToolDenied`。没有审批器，或审批器主动抛出 `ToolApprovalRequired` 表示尚无决定时，无会话的请求抛 `ToolApprovalRequired`，带会话的请求暂停等待续接。
4. 宿主应按 `run_id + call.call_id` 关联用户决定，展示实际工具及参数，不要用模型文本代替批准。取消等待或在请求事件处关闭流不会启动工具。

## 可选：OpenAI 兼容模型

```sh
python -m pip install -e ".[openai]"
python -m unittest discover -s tests -v
```

适配器测试使用 `httpx.MockTransport`，不访问网络。要发起真实请求，请先按[独立模型配置](#独立模型配置)准备文件或设置模型环境变量，再运行：

```sh
python -m examples.openai_chat "请简短介绍一下自己"
```

`OpenAIChatModel(client, model)` 使用宿主管理的 `httpx.AsyncClient`，密钥、服务地址、超时和连接池不进入内核。当前只支持 **Chat Completions**、单个候选、每步至多一个函数调用。适配器发送 `ToolSpec.json_schema()`，拼合参数分片，拒绝重复 JSON 字段。只有正常的 `finish_reason` 和 `[DONE]` 才能结束。截断、并行调用、错误包或断流不会触发工具执行。

## 边界

```text
ChatRuntime.run() → ChatRuntime.stream() → 选取会话与请求插件 ──┐
                                                              ▼
直接嵌入 → AgentRuntime.run() ────────────────────→ AgentRuntime.stream()
                                                        │
             UserMessage → run_loop → ModelExecutor → ContextBuilder → 模型适配器
                               ▲        │
                               │        ├── TextChunk → TextDelta（仅预览）
                               │        ├── Reply → 最终消息
                               │        └── ToolCall → ToolExecutor
                               └────────── ToolResult ──────┘

事件：RunStarted → (MessageAdded | ContextPrepared | TextDelta | ToolApprovalRequested)* → RunEnded
```

| 文件 | 唯一职责 |
| --- | --- |
| `apps/shared/` | 宿主配置、模型和插件组装、一次性审批、对外数据投影 |
| `apps/cli/` | 单次请求、流式终端和本地会话管理 |
| `apps/http/` | Bearer 身份映射、请求校验、ASGI 生命周期和 JSON/SSE 传输 |
| `agent_runtime/chat/contracts.py` | Chat 请求、续接标识、宿主上下文和响应 |
| `agent_runtime/chat/sessions.py` | 按用户隔离内存或文件会话，管理请求期间的独占访问 |
| `agent_runtime/chat/runtime.py` | 组合请求级插件，调用 Agent 流并投影 Chat 输出 |
| `agent_runtime/contracts.py` | 模型接口、消息值、工具描述和执行函数的类型 |
| `agent_runtime/model.py` | 使用本步上下文计划调用模型，归一化增量并校验最终动作 |
| `agent_runtime/context/builder.py` | 合并系统指令与可选资料，按完整轮次选择历史，生成只读计划和统计 |
| `agent_runtime/context/budget.py` | 输入预算、文本和工具计数、缩短过大的工具结果 |
| `agent_runtime/context/summary.py` | 省略历史的可选摘要、离线摘录和错误回退 |
| `agent_runtime/loop.py` | 接收准备好的消息和步数预算；普通调用与审批续接共用模型和工具循环 |
| `agent_runtime/session/log.py` | 内存日志、文件锁、追加写、尾行修复和读取 |
| `agent_runtime/session/state.py` | 校验并重放分支树、轮次和待审批状态 |
| `agent_runtime/session/session.py` | 会话公共操作、只读视图、独占写入和重启恢复 |
| `agent_runtime/session/turn.py` | 绑定当前轮次及工具执行前的持久化检查点 |
| `agent_runtime/tools/registry.py` | 每个插件作用域的工具绑定和可见定义 |
| `agent_runtime/tools/schema.py` | 生成和校验参数契约，冻结 JSON 值 |
| `agent_runtime/tools/permissions.py` | 合并权限策略，检查宿主决定 |
| `agent_runtime/tools/execution.py` | 每次运行独立的调用去重和执行管道 |
| `agent_runtime/providers/openai.py` | 可选的 Chat Completions 请求映射和 SSE 解码 |
| `agent_runtime/events.py` | 只读事件类型，不承载运行控制 |
| `agent_runtime/plugins/api.py` | 插件声明、类型化订阅、钩子和清理回调注册 |
| `agent_runtime/plugins/host.py` | 初始化、作用域隔离、冲突检测、卸载与资源释放 |
| `agent_runtime/runtime.py` | 对外入口、运行 ID、成功/失败/取消生命周期 |
| `plugins/coding/` | 本地 CLI 默认的文件和 Shell 工具，限制工作区、输出与审批范围 |
| `plugins/skills/` | 仅通过公共插件 API 提供技能发现、目录和受控加载工具 |
| `plugins/memory/` | 用户隔离的 SQLite 记忆库、检索与审批写入工具 |
| `plugins/telemetry/` | 只读事件聚合、异步 JSONL 写入和进程内计数 |
| `runtime_bench/` | 标准库离线评测，显式加载可选旧版对照，不参与任何业务请求 |
| `examples/demo.py` | 参考宿主；具体模型、工具、显示逻辑都在内核外 |

- **工具和观察者分开。** 模型只收到消息和 `ToolSpec`，看不到执行函数。工具结果回到模型；观察者返回值不参与决策。观察者同步、按注册顺序调用，慢 I/O 请自行排队。
- **一次请求一个作用域。** 构造器中的插件每次运行都可用；`run(..., plugins=[...])` 只增加本次插件，即使并发也不会修改其他请求的工具表。插件名称、工具名称各自唯一，冲突在开始运行前报错。共享模型和回调自身的并发安全由宿主负责。
- **执行有界。** `max_steps` 是模型调用上限（默认 8）。最后一次调用不提供工具；模型仍请求工具时，执行前报错。未知工具和单次运行内重复的 `call_id` 不会执行。模型或工具异常原样抛出，取消原样传播，不自动重试。需要时间上限时由宿主使用 `asyncio.timeout()`。
- **信任边界。** 仅挂载可信的进程内插件，不扫描目录、不执行动态配置。权限管道约束模型发起的调用，不是 Python 沙箱。观察者能看到原始消息和工具参数，接入日志时注意脱敏。外部副作用的幂等性仍由工具实现保证。

## 验收边界

离线基准验证运行时机制，不评价模型智能，也不保证不同供应商的工具调用兼容性、数据库事务或外部副作用恰好一次。变更执行链时，先跑行为检查，再在同一台机器和解释器上复测性能；不要依据跨机器的绝对耗时作回归判断。

设计参考：[Pi 的执行循环与扩展](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/how-pi-works.md)、[DeepSeek Harness 的插件组合与作用域](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)。这里只采用单循环和显式组合，不复制完整框架。
