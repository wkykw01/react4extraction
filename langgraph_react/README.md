# LangGraph ReAct Agent - LangGraph 实现

这是一个基于 LangGraph 框架的 ReAct Agent,用于文档级关系抽取任务。

## 实现特点

### 1. 基于图的状态管理

使用 LangGraph 的状态机模型:

```
[Agent Node] → [Should Continue?] → [Tools Node] → [Agent Node] → ...
                        ↓
                     [End]
```

### 2. 消息流架构

使用 LangChain 的消息系统:

```python
state = {
    "messages": [HumanMessage, AIMessage, ...],
    "current_step": "agent",
    "tool_executor": executor,
    "extracted_relations": []
}
```

### 3. 节点化设计

- **agent_node**: LLM 推理节点
- **tools_node**: 工具执行节点
- **should_continue**: 条件路由节点

## 使用方法

### 基本使用

```python
from shared.data_loader import DocREDLoader
from shared.tools import ToolExecutor, RelationExtractionTools
from langgraph_react.agent import LangGraphReActAgent

# 初始化
loader = DocREDLoader()
doc = loader.get_sample_document(split="dev", index=0)

# 设置工具
re_tools = RelationExtractionTools(doc, loader.rel_info)
executor = ToolExecutor()
executor.register_tool("GetEntityMentions", "...", re_tools.get_entity_mentions)
# ... 注册其他工具 ...

# 创建并运行 Agent
agent = LangGraphReActAgent(
    max_iterations=8,
    verbose=True
)

results = agent.run(doc, loader.rel_info, executor)
print(agent.get_results_summary())
```

### 运行测试

```bash
# 单文档测试
python test.py
# 选择模式 1
# 输入文档索引: 0
# 输入最大迭代次数: 8

# 批量测试
python test.py
# 选择模式 2
# 输入文档数量: 3
# 输入最大迭代次数: 8
```

## 参数说明

### Agent 参数

- `max_iterations`: 最大迭代次数 (默认 10)
- `verbose`: 是否打印详细日志 (默认 True)

### LLM 配置

通过环境变量配置:

```bash
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_ID=gpt-4
```

## 架构说明

### 状态结构

```python
state = {
    "messages": List[Message],           # 消息历史
    "current_step": str,                 # 当前步骤
    "tool_executor": ToolExecutor,       # 工具执行器
    "extracted_relations": List[Dict],   # 提取的关系
    "document": Document,                # 文档对象
    "rel_info": Dict[str, str]          # 关系信息
}
```

### 节点函数

#### agent_node

负责 LLM 推理:

```python
def agent_node(state: Dict) -> Dict:
    # 1. 构建提示词
    prompt = build_prompt(state)

    # 2. 调用 LLM
    response = self.llm.invoke([HumanMessage(content=prompt)])

    # 3. 更新状态
    new_state["messages"].append(AIMessage(content=response.content))
    return new_state
```

#### tools_node

负责工具执行:

```python
def tools_node(state: Dict) -> Dict:
    # 1. 解析工具调用
    tool_name, param = parse_tool_call(last_message)

    # 2. 执行工具
    result = tool_executor.execute_tool(tool_name, param)

    # 3. 更新状态
    new_state["messages"].append(AIMessage(content=f"工具执行结果: {result}"))
    return new_state
```

#### should_continue

条件路由:

```python
def should_continue(state: Dict) -> str:
    last_message = state["messages"][-1]

    if "工具:" in last_message.content:
        return "tools"  # 继续执行工具
    else:
        return "end"    # 结束
```

### 执行流程

```python
for i in range(max_iterations):
    # 1. Agent 推理
    state = agent_node(state)

    # 2. 路由决策
    next_step = should_continue(state)

    # 3. 根据决策执行
    if next_step == "tools":
        state = tools_node(state)
    else:
        break  # 结束循环
```

## 输出格式

### 标准输出

```
================================================================================
LangGraph ReAct Agent - 分析文档: Skai TV
================================================================================

────────────────────────────────────────────────────────────────────────────────
第 1/8 轮
────────────────────────────────────────────────────────────────────────────────

🤖 Agent 输出:
我需要先查看文档中的实体...
工具: FindEntitiesInSentence 参数: 0

📍 路由决策: tools

🔧 执行工具: FindEntitiesInSentence[0]

📋 工具结果:
句子 [0]: Skai TV is a Greek...
实体:
[0] Skai TV (ORG)
...
```

### 结果摘要

与 Vanilla 版本相同

## 性能优化

### 1. LLM 优化

```python
# 使用更快的模型
agent = LangGraphReActAgent(max_iterations=8)
# 在 .env 中设置: LLM_MODEL_ID=gpt-3.5-turbo
```

### 2. 状态管理优化

```python
# 限制消息历史长度
if len(state["messages"]) > 20:
    state["messages"] = state["messages"][-10:]  # 只保留最近10条
```

### 3. 工具调用优化

- 缓存工具结果
- 智能跳过重复调用
- 并行执行独立工具

## 与 Vanilla 版本对比

### 优势

1. **框架支持**: 自动处理状态管理
2. **可扩展性**: 易于添加新节点
3. **代码简洁**: 框架处理循环逻辑
4. **LangChain 集成**: 可使用 LangChain 生态

### 劣势

1. **学习成本**: 需要理解 LangGraph 概念
2. **调试复杂**: 状态流转不直观
3. **依赖重**: 需要额外的框架依赖
4. **性能开销**: 框架抽象带来的开销

## 常见问题

### Q1: LangGraph 是什么?

LangGraph 是 LangChain 的一个扩展,用于构建有状态的、多轮交互的 Agent。它使用图结构来定义 Agent 的执行流程。

### Q2: 如何添加新节点?

```python
def my_custom_node(state: Dict) -> Dict:
    # 实现节点逻辑
    new_state = state.copy()
    # ... 修改状态 ...
    return new_state

# 在 run() 方法中添加调用
```

### Q3: 如何调试状态流转?

启用详细日志:

```python
agent = LangGraphReActAgent(verbose=True)

# 或者打印状态
print(json.dumps(state, indent=2, ensure_ascii=False))
```

### Q4: 如何使用不同的 LLM?

修改 `__init__` 中的 LLM 初始化:

```python
from langchain_ollama import ChatOllama

self.llm = ChatOllama(model="llama2")
```

## 代码示例

### 自定义状态

```python
# 扩展状态结构
self.state = {
    "messages": [],
    "custom_field": "value",  # 自定义字段
    ...
}
```

### 自定义路由逻辑

```python
def should_continue(self, state: Dict) -> str:
    last_message = state["messages"][-1]

    # 自定义路由逻辑
    if "需要验证" in last_message.content:
        return "verification_node"
    elif "工具:" in last_message.content:
        return "tools"
    else:
        return "end"
```

### 结果处理

```python
# 获取消息历史
for msg in agent.state["messages"]:
    if isinstance(msg, AIMessage):
        print(f"AI: {msg.content}")
    elif isinstance(msg, HumanMessage):
        print(f"Human: {msg.content}")
```

## LangGraph 资源

- [LangGraph 文档](https://python.langchain.com/docs/langgraph)
- [LangChain 文档](https://python.langchain.com/)
- [示例代码](https://github.com/langchain-ai/langgraph/tree/main/examples)

## 扩展建议

1. **添加记忆模块**: 持久化消息历史
2. **实现人机协作**: 添加人工审核节点
3. **多 Agent 协作**: 使用多个专门化 Agent
4. **流式输出**: 支持实时输出
5. **错误恢复**: 添加重试和回滚机制

## 许可证

MIT License
