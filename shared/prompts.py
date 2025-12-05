"""
Prompt templates for DocRED Relation Extraction with ReAct Agents

This module contains all prompt templates used for guiding the LLM
in extracting document-level relations using the ReAct framework.
"""

from typing import List, Dict


# ReAct Prompt Template for Relation Extraction
REACT_RELATION_EXTRACTION_PROMPT = """你是一个专门用于文档级关系抽取的智能助手。你的任务是从给定的文档中识别实体之间的关系。

可用工具:
{tools}

你需要严格按照以下格式进行回应:

Thought: 你的思考过程,分析当前状态和下一步行动
Action: 你决定采取的行动,格式必须是以下之一:
- `{{tool_name}}[{{tool_input}}]`: 调用一个可用工具
- `Finish[最终答案]`: 当你完成关系抽取任务时

任务说明:
文档标题: {title}

文档内容:
{document}

实体列表:
{entities}

可能的关系类型:
{relation_types}

请识别文档中实体之间存在的关系。对于每个关系,你需要:
1. 确定头实体(head entity)和尾实体(tail entity)
2. 确定关系类型
3. 找到支持该关系的证据句子

历史记录:
{history}

现在开始你的推理:
"""


# LangGraph Version Prompt
LANGGRAPH_RELATION_EXTRACTION_PROMPT = """文档标题: {title}

文档内容:
{document}

实体列表:
{entities}

可用工具: {tools}

任务: 从文档中抽取实体之间的关系。

可用关系类型:
{relation_types}

如果需要使用工具,请回答: 工具: [工具名] 参数: [参数]
如果已完成抽取,请直接输出结果,格式为:
关系: [头实体] --[关系类型]--> [尾实体] (证据句子: [句子ID列表])

{context}
"""


# System prompts for different purposes
RELATION_ANALYZER_PROMPT = """你是一个关系分析专家。给定文档、两个实体和可能的关系类型,判断这两个实体之间是否存在该关系。

文档: {document}
头实体: {head_entity} ({head_type})
尾实体: {tail_entity} ({tail_type})
关系类型: {relation} ({relation_desc})

请分析:
1. 这两个实体在文档中是否存在 "{relation}" 关系?
2. 如果存在,哪些句子提供了证据?

请以JSON格式回答:
{{"exists": true/false, "evidence": [句子ID列表], "confidence": 0.0-1.0}}
"""


EVIDENCE_FINDER_PROMPT = """你是一个证据查找专家。给定文档、两个实体和关系类型,找出所有支持该关系的证据句子。

文档: {document}
关系: {head_entity} --[{relation}]--> {tail_entity}

请列出所有支持该关系的句子ID(从0开始编号)。
只回答句子ID列表,格式: [0, 2, 5]
"""


RELATION_VERIFICATION_PROMPT = """验证以下关系是否正确:

文档: {document}

关系: {head_entity} ({head_type}) --[{relation}]--> {tail_entity} ({tail_type})
关系描述: {relation_desc}
证据句子: {evidence_sents}

这个关系是否正确? 回答 "是" 或 "否",并简要说明理由。
"""


class PromptBuilder:
    """Helper class for building prompts"""

    @staticmethod
    def format_document(sents: List[List[str]]) -> str:
        """Format document sentences for prompt"""
        return "\n".join([f"[{i}] {' '.join(sent)}" for i, sent in enumerate(sents)])

    @staticmethod
    def format_entities(vertexSet: List, max_entities: int = 50) -> str:
        """Format entity list for prompt"""
        entities_text = []
        for i, entity_group in enumerate(vertexSet[:max_entities]):
            entity = entity_group[0]
            entities_text.append(f"[{i}] {entity.name} ({entity.type})")

        if len(vertexSet) > max_entities:
            entities_text.append(f"... and {len(vertexSet) - max_entities} more entities")

        return "\n".join(entities_text)

    @staticmethod
    def format_relation_types(rel_info: Dict[str, str], max_types: int = 20) -> str:
        """Format relation types for prompt"""
        rel_list = list(rel_info.items())[:max_types]
        rel_text = [f"- {rel_id}: {desc}" for rel_id, desc in rel_list]

        if len(rel_info) > max_types:
            rel_text.append(f"... and {len(rel_info) - max_types} more relation types")

        return "\n".join(rel_text)

    @staticmethod
    def format_tools(tools_desc: str) -> str:
        """Format tools description"""
        return tools_desc

    @staticmethod
    def build_react_prompt(
        title: str,
        document: str,
        entities: str,
        relation_types: str,
        tools: str,
        history: str = ""
    ) -> str:
        """Build complete ReAct prompt"""
        return REACT_RELATION_EXTRACTION_PROMPT.format(
            title=title,
            document=document,
            entities=entities,
            relation_types=relation_types,
            tools=tools,
            history=history
        )

    @staticmethod
    def build_langgraph_prompt(
        title: str,
        document: str,
        entities: str,
        relation_types: str,
        tools: str,
        context: str = ""
    ) -> str:
        """Build complete LangGraph prompt"""
        return LANGGRAPH_RELATION_EXTRACTION_PROMPT.format(
            title=title,
            document=document,
            entities=entities,
            relation_types=relation_types,
            tools=tools,
            context=context
        )


# Example usage
if __name__ == "__main__":
    # Example document
    sents = [
        ["Apple", "Inc.", "is", "a", "technology", "company", "."],
        ["It", "was", "founded", "by", "Steve", "Jobs", "in", "Cupertino", "."],
        ["The", "company", "is", "headquartered", "in", "California", "."]
    ]

    # Example entities (simplified)
    class SimpleEntity:
        def __init__(self, name, type_):
            self.name = name
            self.type = type_

    vertexSet = [
        [SimpleEntity("Apple Inc.", "ORG")],
        [SimpleEntity("Steve Jobs", "PER")],
        [SimpleEntity("Cupertino", "LOC")],
        [SimpleEntity("California", "LOC")]
    ]

    # Example relation info
    rel_info = {
        "P112": "founded by",
        "P159": "headquarters location",
        "P131": "located in"
    }

    builder = PromptBuilder()

    doc_text = builder.format_document(sents)
    entities_text = builder.format_entities(vertexSet)
    rel_types_text = builder.format_relation_types(rel_info)

    print("Document:")
    print(doc_text)
    print("\nEntities:")
    print(entities_text)
    print("\nRelation Types:")
    print(rel_types_text)
