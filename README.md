# ai-agent-runtime-next

从零搭建的 Python 3.11+ Agent 运行时。与 `ai-agent-runtime` 独立，不导入旧项目。第 03 步：工具注册、结构化参数、权限策略和进程内审批。内核、离线示例和基础测试只需标准库。

## 运行

在项目根目录执行，不需要模型、API Key 或网络：

```sh
python -m examples.demo
python -m examples.approval
python -m unittest discover -s tests -v
```

- `examples.demo`：离线模型先请求 `length`，工具返回 `6`，第二步模型分两段输出 `字符数：` 和 `6`。
- `examples.approval`：确认是否添加一条内存笔记。输入 `y` 执行一次，其他输入或 EOF 拒绝。不会写入磁盘。
- 没有安装可选依赖时，只有 HTTP 适配器测试会跳过。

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
3. 需要审批时先发出只读 `ToolApprovalRequested(run_id, call)`，下次拉取才调用宿主的 `approve_tool(request)`。只有明确返回 `True` 才能执行；监听器的返回值无效。拒绝抛出 `ToolDenied`，缺少审批器抛出 `ToolApprovalRequired`，失败按现有 `RunEnded(failed)` 协议报告。审批事件不写入模型历史。
4. 本步只在当前进程、当前运行内等待审批。宿主应按 `run_id + call.call_id` 关联用户决定，展示实际工具及参数，不要用模型文本代替批准。取消等待或在请求事件处关闭流不会启动工具。没有跨重启恢复、跨运行去重或已执行操作回滚。

## 可选：OpenAI 兼容模型

```sh
python -m pip install -e ".[openai]"
python -m unittest discover -s tests -v
```

适配器测试使用 `httpx.MockTransport`，不访问网络。要发起真实请求，请先在本地配置 `LLM_API_KEY` 和 `LLM_MODEL`，按需设置 `LLM_API_BASE`（默认 `https://api.openai.com/v1`，不要附加 `/chat/completions`），再运行：

```sh
python -m examples.openai_chat "请简短介绍一下自己"
```

`OpenAIChatModel(client, model)` 使用宿主管理的 `httpx.AsyncClient`，密钥、服务地址、超时和连接池不进入内核。当前只支持 **Chat Completions**、单个候选、每步至多一个函数调用。适配器发送 `ToolSpec.json_schema()`，拼合参数分片，拒绝重复 JSON 字段。只有正常的 `finish_reason` 和 `[DONE]` 才能结束。截断、并行调用、错误包或断流不会触发工具执行。

## 边界

```text
Host → AgentRuntime.run() → AgentRuntime.stream() ← 流式调用方
                                  │
             UserMessage → run_loop → stream_step → 模型适配器
                               ▲        │
                               │        ├── TextChunk → TextDelta（仅预览）
                               │        ├── Reply → 最终消息
                               │        └── ToolCall → ToolExecutor
                               └────────── ToolResult ──────┘

事件：RunStarted → (MessageAdded | TextDelta | ToolApprovalRequested)* → RunEnded
```

| 文件 | 唯一职责 |
| --- | --- |
| `agent_runtime/contracts.py` | 模型接口、消息值、工具描述和执行函数的类型 |
| `agent_runtime/model.py` | 归一化两种模型接口，校验单步流和最终动作 |
| `agent_runtime/loop.py` | 维护单次历史和步数预算，协调模型与工具 |
| `agent_runtime/tools/registry.py` | 每个插件作用域的工具绑定和可见定义 |
| `agent_runtime/tools/schema.py` | 生成和校验参数契约，冻结 JSON 值 |
| `agent_runtime/tools/permissions.py` | 合并权限策略，检查宿主决定 |
| `agent_runtime/tools/execution.py` | 每次运行独立的调用去重和执行管道 |
| `agent_runtime/providers/openai.py` | 可选的 Chat Completions 请求映射和 SSE 解码 |
| `agent_runtime/events.py` | 只读事件类型，不承载运行控制 |
| `agent_runtime/plugins.py` | 合并插件、拒绝名称冲突、分发事件、隔离观察者异常 |
| `agent_runtime/runtime.py` | 对外入口、运行 ID、成功/失败/取消生命周期 |
| `examples/demo.py` | 参考宿主；具体模型、工具、显示逻辑都在内核外 |

- **工具和观察者分开。** 模型只收到消息和 `ToolSpec`，看不到执行函数。工具结果回到模型；观察者返回值不参与决策。观察者同步、按注册顺序调用，慢 I/O 请自行排队。
- **一次请求一个作用域。** 构造器中的插件每次运行都可用；`run(..., plugins=[...])` 只增加本次插件，即使并发也不会修改其他请求的工具表。插件名称、工具名称各自唯一，冲突在开始运行前报错。共享模型和回调自身的并发安全由宿主负责。
- **执行有界。** `max_steps` 是模型调用上限（默认 8）。最后一次调用不提供工具；模型仍请求工具时，执行前报错。未知工具和单次运行内重复的 `call_id` 不会执行。模型或工具异常原样抛出，取消原样传播，不自动重试。需要时间上限时由宿主使用 `asyncio.timeout()`。
- **信任边界。** 仅挂载可信的进程内插件，不扫描目录、不执行动态配置。权限管道约束模型发起的调用，不是 Python 沙箱。观察者能看到原始消息和工具参数，接入日志时注意脱敏。外部副作用的幂等性仍由工具实现保证。

## 后续顺序（尚未实现）

1. 第 04 步：插件生命周期与受控行为扩展。观察者仍然只读。
2. 会话、上下文与 Chat：从执行结果提交会话事实，覆盖中断与重放。Trace 和 UI 不作为业务数据源。
3. 接入 CLI、HTTP/SSE，并用旧项目的行为用例做对照。每步先有独立验收，不预建空模块。

设计参考：[Pi 的执行循环与扩展](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/how-pi-works.md)、[DeepSeek Harness 的插件组合与作用域](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)。这里只采用单循环和显式组合，不复制完整框架。
