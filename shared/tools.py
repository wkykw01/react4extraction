"""
Tools for Document-Level Relation Extraction

This module provides specialized tools for the ReAct agent to perform
relation extraction tasks on DocRED dataset.
"""

import json
import re
from typing import Dict, List, Any, Optional, Callable, Tuple
from shared.data_loader import Document


class RelationExtractionTools:
    """Tools for relation extraction tasks"""

    def __init__(self, document: Document, rel_info: Dict[str, str]):
        """
        Initialize tools with a document

        Args:
            document: The DocRED document to analyze
            rel_info: Mapping of relation IDs to descriptions
        """
        self.document = document
        self.rel_info = rel_info

    def get_entity_mentions(self, entity_name: str) -> str:
        """
        Get all mentions of an entity in the document

        Args:
            entity_name: Name of the entity

        Returns:
            String describing all mentions
        """
        print(f"🔍 执行工具 [GetEntityMentions]: {entity_name}")

        result = []
        for i, entity_group in enumerate(self.document.vertexSet):
            if entity_group[0].name.lower() == entity_name.lower():
                result.append(f"实体 [{i}] {entity_group[0].name}:")
                for mention in entity_group:
                    sent_text = " ".join(self.document.sents[mention.sent_id])
                    result.append(f"  - 出现在句子 [{mention.sent_id}]: {sent_text}")
                    result.append(f"    位置: {mention.pos}, 类型: {mention.type}")

        if not result:
            return f"未找到实体 '{entity_name}'"

        return "\n".join(result)

    def get_sentence_context(self, sentence_id: str) -> str:
        """
        Get the context of a specific sentence

        Args:
            sentence_id: ID of the sentence (as string)

        Returns:
            The sentence and its surrounding context
        """
        try:
            sid = int(sentence_id)
        except ValueError:
            return f"错误: 无效的句子ID '{sentence_id}'"

        print(f"📄 执行工具 [GetSentenceContext]: 句子 {sid}")

        if sid < 0 or sid >= len(self.document.sents):
            return f"错误: 句子ID {sid} 超出范围 (0-{len(self.document.sents)-1})"

        result = []

        # Add previous sentence for context
        if sid > 0:
            result.append(f"[{sid-1}] {' '.join(self.document.sents[sid-1])}")

        # Add target sentence
        result.append(f">>> [{sid}] {' '.join(self.document.sents[sid])} <<<")

        # Add next sentence for context
        if sid < len(self.document.sents) - 1:
            result.append(f"[{sid+1}] {' '.join(self.document.sents[sid+1])}")

        return "\n".join(result)

    def find_entities_in_sentence(self, sentence_id: str) -> str:
        """
        Find all entities mentioned in a specific sentence

        Args:
            sentence_id: ID of the sentence

        Returns:
            List of entities in that sentence
        """
        try:
            sid = int(sentence_id)
        except ValueError:
            return f"错误: 无效的句子ID '{sentence_id}'"

        print(f"🔎 执行工具 [FindEntitiesInSentence]: 句子 {sid}")

        if sid < 0 or sid >= len(self.document.sents):
            return f"错误: 句子ID {sid} 超出范围"

        entities_in_sent = []
        for i, entity_group in enumerate(self.document.vertexSet):
            for mention in entity_group:
                if mention.sent_id == sid:
                    entities_in_sent.append(f"[{i}] {mention.name} ({mention.type})")
                    break

        if not entities_in_sent:
            return f"句子 [{sid}] 中没有找到任何实体"

        sent_text = " ".join(self.document.sents[sid])
        result = [f"句子 [{sid}]: {sent_text}", "", "实体:"]
        result.extend(entities_in_sent)

        return "\n".join(result)

    def check_relation_type(self, relation_id: str) -> str:
        """
        Get description of a relation type

        Args:
            relation_id: Relation ID (e.g., "P17", "P131")

        Returns:
            Description of the relation
        """
        print(f"ℹ️  执行工具 [CheckRelationType]: {relation_id}")

        desc = self.rel_info.get(relation_id, "未知关系")
        return f"关系 {relation_id}: {desc}"

    def find_relation_candidates(self, entity1_name: str, entity2_name: str) -> str:
        """
        Find sentences that mention both entities (relation candidates)

        Args:
            entity1_name: Name of first entity
            entity2_name: Name of second entity

        Returns:
            Sentences containing both entities
        """
        print(f"🔗 执行工具 [FindRelationCandidates]: {entity1_name} <-> {entity2_name}")

        # Find entity indices
        entity1_idx = -1
        entity2_idx = -1

        for i, entity_group in enumerate(self.document.vertexSet):
            if entity_group[0].name.lower() == entity1_name.lower():
                entity1_idx = i
            if entity_group[0].name.lower() == entity2_name.lower():
                entity2_idx = i

        if entity1_idx == -1:
            return f"未找到实体 '{entity1_name}'"
        if entity2_idx == -1:
            return f"未找到实体 '{entity2_name}'"

        # Find sentences containing both entities
        entity1_sents = set()
        entity2_sents = set()

        for mention in self.document.vertexSet[entity1_idx]:
            entity1_sents.add(mention.sent_id)

        for mention in self.document.vertexSet[entity2_idx]:
            entity2_sents.add(mention.sent_id)

        common_sents = entity1_sents & entity2_sents

        if not common_sents:
            # Check adjacent sentences
            adjacent_sents = []
            for s1 in entity1_sents:
                for s2 in entity2_sents:
                    if abs(s1 - s2) <= 2:  # Within 2 sentences
                        adjacent_sents.extend([s1, s2])

            if adjacent_sents:
                result = [f"实体 '{entity1_name}' 和 '{entity2_name}' 没有出现在同一句子中,但在相邻句子中:", ""]
                for sid in sorted(set(adjacent_sents)):
                    result.append(f"[{sid}] {' '.join(self.document.sents[sid])}")
                return "\n".join(result)
            else:
                return f"实体 '{entity1_name}' 和 '{entity2_name}' 没有出现在相邻句子中"

        result = [f"实体 '{entity1_name}' 和 '{entity2_name}' 共同出现在以下句子中:", ""]
        for sid in sorted(common_sents):
            result.append(f"[{sid}] {' '.join(self.document.sents[sid])}")

        return "\n".join(result)

    def verify_relation(self, head_entity: str, tail_entity: str, relation_type: str) -> str:
        """
        Verify if a relation exists between two entities

        Args:
            head_entity: Head entity name
            tail_entity: Tail entity name
            relation_type: Relation type ID

        Returns:
            Verification result
        """
        print(f"✓ 执行工具 [VerifyRelation]: {head_entity} --[{relation_type}]--> {tail_entity}")

        # Find entity indices
        head_idx = -1
        tail_idx = -1

        for i, entity_group in enumerate(self.document.vertexSet):
            if entity_group[0].name.lower() == head_entity.lower():
                head_idx = i
            if entity_group[0].name.lower() == tail_entity.lower():
                tail_idx = i

        if head_idx == -1 or tail_idx == -1:
            return "错误: 找不到指定的实体"

        # Check if this relation exists in ground truth
        for label in self.document.labels:
            if label.head == head_idx and label.tail == tail_idx and label.relation == relation_type:
                evidence_sents = [f"[{sid}] {' '.join(self.document.sents[sid])}" for sid in label.evidence]
                rel_desc = self.rel_info.get(relation_type, relation_type)
                return (f"✓ 关系存在于标注数据中!\n"
                        f"关系: {head_entity} --[{relation_type}: {rel_desc}]--> {tail_entity}\n"
                        f"证据句子:\n" + "\n".join(evidence_sents))

        return (f"✗ 该关系不在标注数据中\n"
                f"提示: 这可能是一个新发现的关系,也可能是错误的推断")


class ToolExecutor:
    """
    Tool executor for managing and executing tools
    """

    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, name: str, description: str, func: Callable) -> None:
        """Register a new tool"""
        if name in self.tools:
            print(f"警告: 工具 '{name}' 已存在,将被覆盖")

        self.tools[name] = {"description": description, "func": func}
        print(f"✓ 工具 '{name}' 已注册")

    def get_tool(self, name: str) -> Optional[Callable]:
        """Get a tool function by name"""
        return self.tools.get(name, {}).get("func")

    def get_available_tools(self) -> str:
        """Get formatted description of all available tools"""
        return "\n".join([
            f"- {name}: {info['description']}"
            for name, info in self.tools.items()
        ])

    def execute_tool(self, tool_name: str, tool_input: str) -> str:
        """Execute a tool and return the result"""
        tool_func = self.get_tool(tool_name)
        if tool_func is None:
            return f"错误: 未找到名为 '{tool_name}' 的工具"

        try:
            return tool_func(tool_input)
        except Exception as e:
            return f"工具执行错误: {str(e)}"


# Example usage
if __name__ == "__main__":
    from shared.data_loader import DocREDLoader

    # Load a sample document
    loader = DocREDLoader()
    doc = loader.get_sample_document(split="dev", index=0)

    if doc:
        # Initialize tools
        re_tools = RelationExtractionTools(doc, loader.rel_info)

        # Create tool executor
        executor = ToolExecutor()

        # Register tools
        executor.register_tool(
            "GetEntityMentions",
            "获取实体在文档中的所有提及位置",
            re_tools.get_entity_mentions
        )

        executor.register_tool(
            "GetSentenceContext",
            "获取特定句子及其上下文",
            re_tools.get_sentence_context
        )

        executor.register_tool(
            "FindEntitiesInSentence",
            "查找特定句子中的所有实体",
            re_tools.find_entities_in_sentence
        )

        executor.register_tool(
            "CheckRelationType",
            "查询关系类型的描述",
            re_tools.check_relation_type
        )

        executor.register_tool(
            "FindRelationCandidates",
            "查找同时提及两个实体的句子",
            re_tools.find_relation_candidates
        )

        executor.register_tool(
            "VerifyRelation",
            "验证两个实体之间的关系是否存在",
            re_tools.verify_relation
        )

        # Test tools
        print("=" * 80)
        print("可用工具:")
        print("=" * 80)
        print(executor.get_available_tools())

        print("\n" + "=" * 80)
        print("测试工具:")
        print("=" * 80)

        # Get first two entities
        if len(doc.vertexSet) >= 2:
            entity1 = doc.vertexSet[0][0].name
            entity2 = doc.vertexSet[1][0].name

            print(f"\n测试 1: 查找关系候选")
            result = executor.execute_tool("FindRelationCandidates", f"{entity1}, {entity2}")
            print(result)

            print(f"\n测试 2: 获取句子上下文")
            result = executor.execute_tool("GetSentenceContext", "0")
            print(result)
