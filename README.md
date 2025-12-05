# DocRED ReAct Agents - 文档级关系抽取

本项目实现了两种基于 ReAct (Reasoning and Acting) 框架的智能体,用于 DocRED 数据集上的文档级关系抽取任务。

## 项目简介

**DocRED** (Document-level Relation Extraction Dataset) 是一个大规模文档级关系抽取数据集。本项目提供了两种 ReAct Agent 实现:

1. **Vanilla ReAct**: 手写实现的 ReAct 智能体
2. **LangGraph ReAct**: 基于 LangGraph 框架的 ReAct 智能体

两种实现都采用相同的工具集和提示词模板,便于对比性能和实现方式的差异。

## 项目结构

```
.
├── README.md                   # 项目总体说明
├── requirements.txt            # Python 依赖
├── .env                       # 环境变量配置
├── data/                      # DocRED 数据集
│   ├── train_annotated.json
│   ├── dev.json
│   ├── test.json
│   └── rel_info.json
├── shared/                    # 共享模块
│   ├── llm_client.py         # LLM 客户端封装
│   ├── data_loader.py        # 数据加载器
│   ├── prompts.py            # 提示词模板
│   └── tools.py              # 关系抽取工具
├── vanilla_react/            # 手写 ReAct 实现
│   ├── agent.py              # Agent 核心逻辑
│   ├── test.py               # 测试脚本
│   └── README.md             # 详细说明
├── langgraph_react/          # LangGraph ReAct 实现
│   ├── agent.py              # Agent 核心逻辑
│   ├── test.py               # 测试脚本
│   └── README.md             # 详细说明
└── results/                  # 实验结果
    ├── vanilla_react/
    └── langgraph_react/
```

## 快速开始

### 1. 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env .env.local
# 编辑 .env 文件,填入你的 API 配置
```

**.env 配置示例:**

```bash
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_ID=gpt-4
LLM_TIMEOUT=60
```

### 2. 数据准备

DocRED 数据集已包含在 `data/` 目录中。数据集结构:

- `train_annotated.json`: 训练集 (3,053 documents)
- `dev.json`: 开发集 (1,000 documents)
- `test.json`: 测试集 (1,000 documents)
- `rel_info.json`: 关系类型描述 (96 种关系)

### 3. 运行测试

#### Vanilla ReAct Agent

```bash
# 运行测试脚本
python vanilla_react/test.py

# 选择测试模式:
# 1 - 单文档测试
# 2 - 批量测试
```

#### LangGraph ReAct Agent

```bash
# 运行测试脚本
python langgraph_react/test.py

# 选择测试模式:
# 1 - 单文档测试
# 2 - 批量测试
```

## 核心功能

### 1. 数据加载 (shared/data_loader.py)

提供 DocRED 数据集的加载和解析功能:

- `DocREDLoader`: 数据集加载器
- `Document`: 文档数据结构
- `Entity`: 实体表示
- `Relation`: 关系表示

### 2. 工具系统 (shared/tools.py)

为 Agent 提供以下工具:

- **GetEntityMentions**: 获取实体的所有提及位置
- **GetSentenceContext**: 获取句子及其上下文
- **FindEntitiesInSentence**: 查找句子中的实体
- **CheckRelationType**: 查询关系类型描述
- **FindRelationCandidates**: 查找包含两个实体的句子
- **VerifyRelation**: 验证关系是否存在(对照标注数据)

### 3. 提示词模板 (shared/prompts.py)

- `REACT_RELATION_EXTRACTION_PROMPT`: Vanilla ReAct 提示词
- `LANGGRAPH_RELATION_EXTRACTION_PROMPT`: LangGraph 提示词
- `PromptBuilder`: 提示词构建辅助类

### 4. LLM 客户端 (shared/llm_client.py)

统一的 LLM 调用接口,支持:

- OpenAI API 兼容服务
- 流式响应
- 环境变量配置

## 实验结果

实验结果保存在 `results/` 目录下,包括:

- 提取的关系列表
- 与标注数据的对比
- 执行时间统计
- JSON 格式的详细结果

## 两种实现对比

| 特性 | Vanilla ReAct | LangGraph ReAct |
|------|---------------|-----------------|
| 实现方式 | 手写循环控制 | 基于图的状态管理 |
| 代码复杂度 | 中等 | 较低 |
| 可扩展性 | 需手动管理 | 框架自动管理 |
| 调试难度 | 较易 | 依赖框架理解 |
| 性能 | 直接控制 | 框架开销 |

## DocRED 数据集说明

### 数据结构

每个文档包含:

```json
{
  "title": "文档标题",
  "sents": [["句子", "1"], ["句子", "2"]],
  "vertexSet": [
    [{"name": "实体1", "type": "PER", "pos": [0, 1], "sent_id": 0}]
  ],
  "labels": [
    {"h": 0, "t": 1, "r": "P17", "evidence": [0, 1]}
  ]
}
```

### 关系类型

96 种关系类型,例如:

- P17: country (国家)
- P131: located in (位于)
- P112: founded by (创立者)
- P159: headquarters location (总部位置)
- ...

完整列表见 `data/rel_info.json`

## 使用示例

### 单文档分析

```python
from shared.llm_client import HelloAgentsLLM
from shared.data_loader import DocREDLoader
from shared.tools import ToolExecutor, RelationExtractionTools
from vanilla_react.agent import VanillaReActAgent

# 加载数据
loader = DocREDLoader()
doc = loader.get_sample_document(split="dev", index=0)

# 初始化工具
re_tools = RelationExtractionTools(doc, loader.rel_info)
executor = ToolExecutor()
# ... 注册工具 ...

# 创建 Agent
llm = HelloAgentsLLM()
agent = VanillaReActAgent(llm, executor, max_steps=8)

# 运行
results = agent.run(doc, loader.rel_info)
print(agent.get_results_summary())
```

## 科研规范

本项目遵循以下科研规范:

1. **模块化设计**: 清晰的模块划分,便于复现和扩展
2. **文档完整**: 每个模块都有详细的文档字符串
3. **结果可复现**: 完整的配置管理和结果保存
4. **代码规范**: 遵循 PEP 8 规范
5. **版本控制**: 使用 Git 进行版本管理

## 论文引用

如果使用本项目进行研究,请引用 DocRED 数据集:

```bibtex
@inproceedings{yao2019docred,
  title={DocRED: A Large-Scale Document-Level Relation Extraction Dataset},
  author={Yao, Yuan and Ye, Deming and Li, Peng and Han, Xu and Lin, Yankai and Liu, Zhenghao and Liu, Zhiyuan and Huang, Lixin and Zhou, Jie and Sun, Maosong},
  booktitle={ACL},
  year={2019}
}
```

## 常见问题

### Q1: 如何更换不同的 LLM?

修改 `.env` 文件中的 `LLM_MODEL_ID` 和 `LLM_BASE_URL`。

### Q2: 如何调整推理步数?

在创建 Agent 时设置 `max_steps` 参数:

```python
agent = VanillaReActAgent(llm, executor, max_steps=10)
```

### Q3: 如何评估结果?

结果保存在 `results/` 目录,包含提取的关系和标准答案,可自行计算 Precision、Recall、F1 等指标。

## 许可证

MIT License

---

**Happy Research! 🚀**
