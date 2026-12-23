# ai-agent-runtime-next

从零搭建的 Python 3.11+ Agent 运行时。与 `ai-agent-runtime` 独立，不导入旧项目。第 02 步：模型流式协议和统一执行循环。内核、离线示例和基础测试只需标准库。

## 运行

在项目根目录执行，不需要模型、API Key 或网络：

```sh
python -m examples.demo
python -m unittest discover -s tests -v
```

离线模型先请求 `length`，工具返回 `6`，第二步模型分两段输出 `字符数：` 和 `6`。示例直接消费文本增量，另一个只读插件记录生命周期。没有安装可选依赖时，只有 HTTP 适配器测试会跳过。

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

## 可选：OpenAI 兼容模型

```sh
python -m pip install -e ".[openai]"
python -m unittest discover -s tests -v
```

适配器测试使用 `httpx.MockTransport`，不访问网络。要发起真实请求，请先在本地配置 `LLM_API_KEY` 和 `LLM_MODEL`，按需设置 `LLM_API_BASE`（默认 `https://api.openai.com/v1`，不要附加 `/chat/completions`），再运行：

```sh
python -m examples.openai_chat "请简短介绍一下自己"
```

`OpenAIChatModel(client, model)` 使用宿主管理的 `httpx.AsyncClient`，密钥、服务地址、超时和连接池不进入内核。当前只支持 **Chat Completions**、单个候选、每步至多一个函数调用，参数为 `{"argument": "文本"}`。适配器拼合工具参数分片；只有正常的 `finish_reason` 和 `[DONE]` 才能结束。截断、并行调用、错误包或断流不会触发工具执行。

## 边界

```text
Host → AgentRuntime.run() → AgentRuntime.stream() ← 流式调用方
                                  │
             UserMessage → run_loop → stream_step → 模型适配器
                               ▲        │
                               │        ├── TextChunk → TextDelta（仅预览）
                               │        ├── Reply → 最终消息
                               │        └── ToolCall → 校验 → Tool.execute
                               └────────── ToolResult ──────────┘

事件：RunStarted → (MessageAdded | TextDelta)* → RunEnded
```

| 文件 | 唯一职责 |
| --- | --- |
| `agent_runtime/contracts.py` | 模型接口、消息值、工具描述和执行函数的类型 |
| `agent_runtime/model.py` | 归一化两种模型接口，校验单步流和最终动作 |
| `agent_runtime/loop.py` | 维护单次历史，调用模型、校验并执行工具，限制步数 |
| `agent_runtime/providers/openai.py` | 可选的 Chat Completions 请求映射和 SSE 解码 |
| `agent_runtime/events.py` | 只读事件类型，不承载运行控制 |
| `agent_runtime/plugins.py` | 合并插件、拒绝名称冲突、分发事件、隔离观察者异常 |
| `agent_runtime/runtime.py` | 对外入口、运行 ID、成功/失败/取消生命周期 |
| `examples/demo.py` | 参考宿主；具体模型、工具、显示逻辑都在内核外 |

- **工具和观察者分开。** 模型只收到消息和 `ToolSpec`，看不到执行函数。工具结果回到模型；观察者返回值不参与决策。观察者同步、按注册顺序调用，慢 I/O 请自行排队。
- **一次请求一个作用域。** 构造器中的插件每次运行都可用；`run(..., plugins=[...])` 只增加本次插件，即使并发也不会修改其他请求的工具表。插件名称、工具名称各自唯一，冲突在开始运行前报错。共享模型和回调自身的并发安全由宿主负责。
- **执行有界。** `max_steps` 是模型调用上限（默认 8）。最后一次调用不提供工具；模型仍请求工具时，执行前报错。未知工具和单次运行内重复的 `call_id` 不会执行。模型或工具异常原样抛出，取消原样传播，不自动重试。需要时间上限时由宿主使用 `asyncio.timeout()`。
- **信任边界。** 只显式传入可信的进程内插件，不扫描目录、不执行动态配置。观察者能看到原始消息，示例仅用于本地演示。目前没有权限审批、沙箱或持久化幂等保证，先只接无副作用的工具。

## 后续顺序（尚未实现）

1. 第 03 步：工具注册、结构化参数、校验和权限治理；未授权不能产生外部副作用。
2. 插件生命周期与受控行为扩展。观察者仍然只读。
3. 会话、上下文与 Chat：从执行结果提交会话事实，覆盖中断与重放。Trace 和 UI 不作为业务数据源。
4. 接入 CLI、HTTP/SSE，并用旧项目的行为用例做对照。每步先有独立验收，不预建空模块。

设计参考：[Pi 的执行循环与扩展](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/how-pi-works.md)、[DeepSeek Harness 的插件组合与作用域](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)。这里只采用单循环和显式组合，不复制完整框架。
