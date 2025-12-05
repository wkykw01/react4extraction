"""
Vanilla ReAct Agent for DocRED Relation Extraction

This module implements a hand-written ReAct agent that performs
document-level relation extraction on the DocRED dataset.
"""

import re
import sys
import os
from typing import List, Dict, Optional, Tuple

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.llm_client import HelloAgentsLLM
from shared.data_loader import DocREDLoader, Document
from shared.prompts import PromptBuilder, REACT_RELATION_EXTRACTION_PROMPT
from shared.tools import ToolExecutor, RelationExtractionTools


class VanillaReActAgent:
    """
    Hand-written ReAct Agent for Document-Level Relation Extraction

    This agent uses the ReAct (Reasoning and Acting) framework to iteratively
    reason about and extract relations from documents.
    """

    def __init__(
        self,
        llm_client: HelloAgentsLLM,
        tool_executor: ToolExecutor,
        max_steps: int = 10,
        verbose: bool = True
    ):
        """
        Initialize the ReAct agent

        Args:
            llm_client: LLM client for reasoning
            tool_executor: Tool executor for actions
            max_steps: Maximum number of reasoning steps
            verbose: Whether to print detailed logs
        """
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.verbose = verbose
        self.history = []
        self.extracted_relations = []

    def run(self, document: Document, rel_info: Dict[str, str]) -> List[Dict]:
        """
        Run the agent on a document to extract relations

        Args:
            document: DocRED document to analyze
            rel_info: Mapping of relation IDs to descriptions

        Returns:
            List of extracted relations
        """
        self.history = []
        self.extracted_relations = []

        # Build prompt components
        prompt_builder = PromptBuilder()
        doc_text = prompt_builder.format_document(document.sents)
        entities_text = prompt_builder.format_entities(document.vertexSet)
        rel_types_text = prompt_builder.format_relation_types(rel_info, max_types=30)
        tools_desc = self.tool_executor.get_available_tools()

        if self.verbose:
            print("\n" + "=" * 80)
            print(f"开始分析文档: {document.title}")
            print("=" * 80)

        current_step = 0

        while current_step < self.max_steps:
            current_step += 1

            if self.verbose:
                print(f"\n{'─' * 80}")
                print(f"第 {current_step}/{self.max_steps} 步")
                print(f"{'─' * 80}")

            # Build prompt
            history_str = "\n".join(self.history) if self.history else "无"

            prompt = REACT_RELATION_EXTRACTION_PROMPT.format(
                title=document.title,
                document=doc_text,
                entities=entities_text,
                relation_types=rel_types_text,
                tools=tools_desc,
                history=history_str
            )

            # Get LLM response
            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)

            if not response_text:
                print("❌ 错误: LLM未能返回有效响应")
                break

            # Parse response
            thought, action = self._parse_output(response_text)

            if thought and self.verbose:
                print(f"\n💭 思考: {thought}")

            if not action:
                print("⚠️ 警告: 未能解析出有效的Action,流程终止")
                break

            # Check if finished
            if action.startswith("Finish"):
                final_answer = self._parse_action_input(action)
                if self.verbose:
                    print(f"\n🎉 完成! 最终答案:")
                    print(final_answer)

                # Parse extracted relations from final answer
                self._parse_final_relations(final_answer)
                break

            # Parse and execute action
            tool_name, tool_input = self._parse_action(action)

            if not tool_name or not tool_input:
                self.history.append("Observation: 无效的Action格式,请检查")
                continue

            if self.verbose:
                print(f"\n🔧 行动: {tool_name}[{tool_input}]")

            # Execute tool
            observation = self.tool_executor.execute_tool(tool_name, tool_input)

            if self.verbose:
                print(f"\n👁️ 观察:\n{observation}")

            # Update history
            self.history.append(f"Thought: {thought}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        if current_step >= self.max_steps:
            print(f"\n⏱️ 已达到最大步数 ({self.max_steps}),流程终止")

        return self.extracted_relations

    def _parse_output(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse LLM output to extract Thought and Action"""
        thought_match = re.search(r"Thought:\s*(.+?)(?=\nAction:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.+?)(?=\n|$)", text, re.DOTALL)

        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None

        return thought, action

    def _parse_action(self, action_text: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse action text to extract tool name and input"""
        match = re.match(r"(\w+)\[(.+)\]", action_text.strip())
        if match:
            return match.group(1), match.group(2)
        return None, None

    def _parse_action_input(self, action_text: str) -> str:
        """Extract input from action text"""
        match = re.match(r"\w+\[(.+)\]", action_text.strip(), re.DOTALL)
        return match.group(1).strip() if match else ""

    def _parse_final_relations(self, final_answer: str) -> None:
        """Parse extracted relations from final answer"""
        # Simple parsing - look for relation patterns
        # Format: entity1 --[relation]--> entity2 (evidence: [1, 2, 3])
        pattern = r"(.+?)\s*--\[(.+?)\]-->\s*(.+?)(?:\s*\(证据.*?(\[[\d,\s]+\])\))??"

        matches = re.findall(pattern, final_answer)

        for match in matches:
            head, rel, tail, evidence = match
            relation = {
                "head": head.strip(),
                "relation": rel.strip(),
                "tail": tail.strip(),
                "evidence": evidence.strip() if evidence else "[]"
            }
            self.extracted_relations.append(relation)

    def get_results_summary(self) -> str:
        """Get a summary of extraction results"""
        if not self.extracted_relations:
            return "未提取到任何关系"

        summary = [f"共提取到 {len(self.extracted_relations)} 个关系:\n"]

        for i, rel in enumerate(self.extracted_relations, 1):
            summary.append(
                f"{i}. {rel['head']} --[{rel['relation']}]--> {rel['tail']}"
            )
            if rel.get('evidence'):
                summary.append(f"   证据: {rel['evidence']}")

        return "\n".join(summary)


# Example usage
if __name__ == "__main__":
    # Initialize components
    print("初始化组件...")

    llm = HelloAgentsLLM()
    loader = DocREDLoader()

    # Load a sample document
    print("加载样本文档...")
    doc = loader.get_sample_document(split="dev", index=0)

    if doc:
        # Initialize tools
        re_tools = RelationExtractionTools(doc, loader.rel_info)
        executor = ToolExecutor()

        # Register tools
        executor.register_tool(
            "GetEntityMentions",
            "获取实体在文档中的所有提及位置。输入:实体名称",
            re_tools.get_entity_mentions
        )

        executor.register_tool(
            "GetSentenceContext",
            "获取特定句子及其上下文。输入:句子ID(数字)",
            re_tools.get_sentence_context
        )

        executor.register_tool(
            "FindEntitiesInSentence",
            "查找特定句子中的所有实体。输入:句子ID(数字)",
            re_tools.find_entities_in_sentence
        )

        executor.register_tool(
            "CheckRelationType",
            "查询关系类型的描述。输入:关系ID(如P17)",
            re_tools.check_relation_type
        )

        executor.register_tool(
            "FindRelationCandidates",
            "查找同时提及两个实体的句子。输入:实体1名称,实体2名称",
            re_tools.find_relation_candidates
        )

        executor.register_tool(
            "VerifyRelation",
            "验证两个实体之间的关系是否存在。输入:头实体,尾实体,关系类型",
            re_tools.verify_relation
        )

        # Create and run agent
        agent = VanillaReActAgent(llm, executor, max_steps=8, verbose=True)

        print("\n" + "=" * 80)
        print("运行 Vanilla ReAct Agent")
        print("=" * 80)

        results = agent.run(doc, loader.rel_info)

        print("\n" + "=" * 80)
        print("提取结果")
        print("=" * 80)
        print(agent.get_results_summary())

        print("\n" + "=" * 80)
        print("标准答案(部分)")
        print("=" * 80)
        for i, label in enumerate(doc.labels[:5], 1):
            head_name = doc.get_entity_name(label.head)
            tail_name = doc.get_entity_name(label.tail)
            rel_desc = loader.get_relation_description(label.relation)
            print(f"{i}. {head_name} --[{label.relation}: {rel_desc}]--> {tail_name}")
            print(f"   证据: {label.evidence}")
