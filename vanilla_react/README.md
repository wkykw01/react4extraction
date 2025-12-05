# Vanilla ReAct Agent - 手写实现

这是一个手写的 ReAct (Reasoning and Acting) Agent,用于文档级关系抽取任务。

## 实现特点

### 1. 纯 Python 实现

不依赖复杂的框架,使用简单的循环和条件判断实现 ReAct 流程:

```
初始化 → 思考 → 行动 → 观察 → 思考 → ... → 完成
```

### 2. 清晰的控制流

```python
while current_step < max_steps:
    # 1. 构建提示词
    prompt = build_prompt(history)

    # 2. LLM 推理
    response = llm.think(prompt)

    # 3. 解析输出
    thought, action = parse_output(response)

    # 4. 执行行动
    if action.startswith("Finish"):
        break
    observation = execute_tool(action)

    # 5. 更新历史
    history.append(thought, action, observation)
```

### 3. 模块化设计

- `VanillaReActAgent`: 核心 Agent 类
- `_parse_output()`: 解析 LLM 输出
- `_parse_action()`: 解析工具调用
- `_parse_final_relations()`: 解析最终结果

## 使用方法

### 基本使用

```python
from shared.llm_client import HelloAgentsLLM
from shared.data_loader import DocREDLoader
from shared.tools import ToolExecutor, RelationExtractionTools
from vanilla_react.agent import VanillaReActAgent

# 初始化
llm = HelloAgentsLLM()
loader = DocREDLoader()
doc = loader.get_sample_document(split="dev", index=0)

# 设置工具
re_tools = RelationExtractionTools(doc, loader.rel_info)
executor = ToolExecutor()
executor.register_tool("GetEntityMentions", "...", re_tools.get_entity_mentions)
# ... 注册其他工具 ...

# 创建并运行 Agent
agent = VanillaReActAgent(
    llm_client=llm,
    tool_executor=executor,
    max_steps=8,
    verbose=True
)

results = agent.run(doc, loader.rel_info)
print(agent.get_results_summary())
```

### 运行测试

```bash
# 单文档测试
python test.py
# 选择模式 1
# 输入文档索引: 0
# 输入最大步数: 8

# 批量测试
python test.py
# 选择模式 2
# 输入文档数量: 3
# 输入最大步数: 8
```

## 参数说明

### Agent 参数

- `llm_client`: LLM 客户端实例
- `tool_executor`: 工具执行器
- `max_steps`: 最大推理步数 (默认 10)
- `verbose`: 是否打印详细日志 (默认 True)

### 工具配置

必须注册以下工具:

1. **GetEntityMentions**: 获取实体提及
2. **GetSentenceContext**: 获取句子上下文
3. **FindEntitiesInSentence**: 查找句子中的实体
4. **CheckRelationType**: 查询关系类型
5. **FindRelationCandidates**: 查找关系候选
6. **VerifyRelation**: 验证关系

## 输出格式

### 标准输出

```
================================================================================
开始分析文档: Skai TV
================================================================================

────────────────────────────────────────────────────────────────────────────────
第 1/8 步
────────────────────────────────────────────────────────────────────────────────

💭 思考: 我需要先了解文档中有哪些实体...

🔧 行动: FindEntitiesInSentence[0]

👁️ 观察:
句子 [0]: ...
实体:
[0] Skai TV (ORG)
[1] Greek (LOC)
...
```

### 结果摘要

```
共提取到 5 个关系:

1. Skai TV --[P17]--> Greece
   证据: [0, 4]
2. Skai TV --[P159]--> Piraeus
   证据: [0]
...
```

### JSON 结果

保存在 `results/vanilla_react/` 目录:

```json
{
  "title": "Skai TV",
  "extracted_count": 5,
  "ground_truth_count": 7,
  "elapsed_time": 45.23,
  "extracted_relations": [
    {
      "head": "Skai TV",
      "relation": "P17",
      "tail": "Greece",
      "evidence": "[0, 4]"
    }
  ]
}
```

## 性能优化

### 1. 调整最大步数

```python
agent = VanillaReActAgent(llm, executor, max_steps=12)  # 增加步数
```

### 2. 优化提示词

编辑 `shared/prompts.py` 中的 `REACT_RELATION_EXTRACTION_PROMPT`

### 3. 工具调用策略

- 先使用 `FindRelationCandidates` 筛选候选
- 再使用 `VerifyRelation` 验证
- 避免重复调用相同工具

## 常见问题

### Q1: Agent 无法正确解析工具调用?

**原因**: LLM 输出格式不符合预期

**解决**:
1. 检查提示词中的格式说明
2. 调整 `_parse_action()` 的正则表达式
3. 在提示词中添加更多示例

### Q2: 提取结果为空?

**原因**: Agent 提前终止或未输出 Finish

**解决**:
1. 增加 `max_steps`
2. 检查 LLM 输出是否包含 "Finish"
3. 优化提示词引导 Agent 完成任务

### Q3: 执行时间过长?

**原因**: 步数过多或 LLM 响应慢

**解决**:
1. 减少 `max_steps`
2. 优化工具调用逻辑
3. 使用更快的 LLM 模型

## 代码示例

### 自定义工具

```python
def my_custom_tool(input_str):
    """自定义工具示例"""
    # 实现你的逻辑
    return f"处理结果: {input_str}"

# 注册工具
executor.register_tool(
    "MyTool",
    "工具描述",
    my_custom_tool
)
```

### 结果后处理

```python
results = agent.run(doc, loader.rel_info)

# 过滤结果
filtered_results = [
    r for r in results
    if r['relation'] in ['P17', 'P131', 'P159']
]

# 去重
unique_results = list({
    (r['head'], r['relation'], r['tail']): r
    for r in results
}.values())
```

## 与 LangGraph 版本对比

| 特性 | Vanilla ReAct | LangGraph ReAct |
|------|---------------|-----------------|
| 学习曲线 | 平缓 | 需要理解框架 |
| 自定义程度 | 高 | 受框架限制 |
| 调试难度 | 容易 | 需要理解状态机 |
| 代码量 | ~300 行 | ~250 行 |
| 性能 | 直接控制 | 框架开销 |

## 扩展建议

1. **添加中间结果缓存**: 避免重复工具调用
2. **实现工具调用优化**: 智能选择工具顺序
3. **添加置信度评分**: 为提取的关系打分
4. **支持批量处理**: 并行处理多个文档
5. **添加可视化**: 展示推理过程

## 许可证

MIT License
