# ai-agent-runtime-next

从零搭建的 Python 3.11+ Agent 运行时。与 `ai-agent-runtime` 独立，不导入旧项目。当前为第 1 步：验证最小执行闭环，运行和测试只需标准库。

## 运行

在项目根目录执行，不需要模型、API Key 或网络：

```sh
python -m examples.demo
python -m unittest discover -s tests -v
```

示例中，离线模型提出一次 `length` 调用，计数插件返回 `6`，模型再回答 `字符数：6`。控制台输出来自另一个只读插件。删除这两个插件也能运行，不用改循环。

## 边界

```text
Host: AgentRuntime(model, plugins=...).run(prompt, plugins=...)
  │  组合本次可用的工具和观察者
  ▼
  UserMessage → Model.complete ── Reply → 返回
                    ▲       │
                    │    ToolCall
                    │       ▼
                    └── ToolResult ← 已注册的 Tool.execute

  事件：RunStarted → MessageAdded* → RunEnded
```

| 文件 | 唯一职责 |
| --- | --- |
| `agent_runtime/contracts.py` | 模型接口、消息值、工具描述和执行函数的类型 |
| `agent_runtime/loop.py` | 维护单次历史，调用模型、校验并执行工具，限制步数 |
| `agent_runtime/events.py` | 只读事件类型，不承载运行控制 |
| `agent_runtime/plugins.py` | 合并插件、拒绝名称冲突、分发事件、隔离观察者异常 |
| `agent_runtime/runtime.py` | 对外入口、运行 ID、成功/失败/取消生命周期 |
| `examples/demo.py` | 参考宿主；具体模型、工具、显示逻辑都在内核外 |

- **工具和观察者分开。** 模型只收到消息和 `ToolSpec`，看不到执行函数。工具结果回到模型；观察者返回值不参与决策。观察者同步、按注册顺序调用，慢 I/O 请自行排队。
- **一次请求一个作用域。** 构造器中的插件每次运行都可用；`run(..., plugins=[...])` 只增加本次插件，即使并发也不会修改其他请求的工具表。插件名称、工具名称各自唯一，冲突在开始运行前报错。共享模型和回调自身的并发安全由宿主负责。
- **执行有界。** `max_steps` 是模型调用上限（默认 8）。最后一次调用不提供工具；模型仍请求工具时，执行前报错。未知工具和单次运行内重复的 `call_id` 不会执行。模型或工具异常原样抛出，取消原样传播，不自动重试。需要时间上限时由宿主使用 `asyncio.timeout()`。
- **信任边界。** 只显式传入可信的进程内插件，不扫描目录、不执行动态配置。观察者能看到原始消息，示例仅用于本地演示。目前没有权限审批、沙箱或持久化幂等保证，先只接无副作用的工具。

## 后续顺序（尚未实现）

1. 模型流式协议：用假模型验证增量、终态、取消，再实现真实供应商适配器。
2. 工具协议：结构化参数、校验、授权和审批；未授权不能产生外部副作用。
3. 会话与 Chat：从执行结果提交会话事实，覆盖中断与重放。Trace 和 UI 只订阅事件，不作为业务数据源。
4. 接入 CLI、HTTP/SSE，并用旧项目的行为用例做对照。每步先有独立验收，不预建空模块。

设计参考：[Pi 的执行循环与扩展](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/how-pi-works.md)、[DeepSeek Harness 的插件组合与作用域](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)。这里只采用单循环和显式组合，不复制完整框架。
