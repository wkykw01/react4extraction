"""
LangGraph ReAct Agent for DocRED Relation Extraction

This module implements a LangGraph-based ReAct agent that performs
document-level relation extraction on the DocRED dataset.
"""

import re
import sys
import os
from typing import Dict, List, Any, Optional
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.data_loader import DocREDLoader, Document
from shared.prompts import PromptBuilder, LANGGRAPH_RELATION_EXTRACTION_PROMPT
from shared.tools import ToolExecutor, RelationExtractionTools

load_dotenv()


class LangGraphReActAgent:
    """
    LangGraph-based ReAct Agent for Document-Level Relation Extraction

    This agent uses LangGraph's state management and node-based execution
    to perform iterative relation extraction.
    """

    def __init__(self, max_iterations: int = 10, verbose: bool = True):
        """
        Initialize the LangGraph ReAct agent

        Args:
            max_iterations: Maximum number of iterations
            verbose: Whether to print detailed logs
        """
        self.max_iterations = max_iterations
        self.verbose = verbose

        # Initialize LLM
        self.llm = ChatOpenAI(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            model=os.getenv("LLM_MODEL_ID"),
            temperature=0
        )

        # State
        self.state = {
            "messages": [],
            "current_step": "start",
            "tool_executor": None,
            "extracted_relations": [],
            "document": None,
            "rel_info": {}
        }

    def should_continue(self, state: Dict) -> str:
        """
        Routing function: decide whether to continue or end

        Args:
            state: Current state

        Returns:
            "tools" if tool use is needed, "end" otherwise
        """
        last_message = state["messages"][-1] if state["messages"] else None

        if isinstance(last_message, AIMessage):
            content = last_message.content

            # Check for tool calls
            if "工具:" in content and "参数:" in content:
                return "tools"

            # Check for Finish action
            if "Finish" in content or "完成" in content:
                return "end"

        return "end"

    def agent_node(self, state: Dict) -> Dict:
        """
        Agent reasoning node

        Args:
            state: Current state

        Returns:
            Updated state
        """
        # Build prompt
        prompt_builder = PromptBuilder()

        doc = state["document"]
        rel_info = state["rel_info"]
        tool_executor = state["tool_executor"]

        doc_text = prompt_builder.format_document(doc.sents)
        entities_text = prompt_builder.format_entities(doc.vertexSet)
        rel_types_text = prompt_builder.format_relation_types(rel_info, max_types=30)
        tools_desc = tool_executor.get_available_tools()

        # Get context from previous messages
        context = ""
        if len(state["messages"]) > 1:
            last_msg = state["messages"][-1].content
            if "工具执行结果:" in last_msg:
                context = f"\n上一步{last_msg}"

        prompt = LANGGRAPH_RELATION_EXTRACTION_PROMPT.format(
            title=doc.title,
            document=doc_text,
            entities=entities_text,
            relation_types=rel_types_text,
            tools=tools_desc,
            context=context
        )

        # Call LLM
        response = self.llm.invoke([HumanMessage(content=prompt)])
        text = response.content

        if self.verbose:
            print(f"\n🤖 Agent 输出:\n{text}")

        # Update state
        new_state = state.copy()
        new_state["messages"] = state["messages"] + [AIMessage(content=text)]
        new_state["current_step"] = "agent"

        return new_state

    def tools_node(self, state: Dict) -> Dict:
        """
        Tool execution node

        Args:
            state: Current state

        Returns:
            Updated state
        """
        last_message = state["messages"][-1]
        tool_executor = state["tool_executor"]

        if isinstance(last_message, AIMessage):
            content = last_message.content

            # Parse tool call
            if "工具:" in content and "参数:" in content:
                tool_match = re.search(r'工具:\s*(\w+)', content)
                param_match = re.search(r'参数:\s*(.+?)(?=\n|$)', content)

                if tool_match and param_match:
                    tool_name = tool_match.group(1)
                    param = param_match.group(1).strip()

                    if self.verbose:
                        print(f"\n🔧 执行工具: {tool_name}[{param}]")

                    # Execute tool
                    result = tool_executor.execute_tool(tool_name, param)

                    if self.verbose:
                        print(f"\n📋 工具结果:\n{result}")

                    # Update state
                    new_state = state.copy()
                    new_state["messages"] = state["messages"] + [
                        AIMessage(content=f"工具执行结果: {result}")
                    ]
                    new_state["current_step"] = "tools"
                    return new_state

        return state

    def run(self, document: Document, rel_info: Dict[str, str], tool_executor: ToolExecutor) -> List[Dict]:
        """
        Run the agent on a document

        Args:
            document: DocRED document
            rel_info: Relation descriptions
            tool_executor: Tool executor

        Returns:
            List of extracted relations
        """
        # Initialize state
        self.state = {
            "messages": [HumanMessage(content=f"开始分析文档: {document.title}")],
            "current_step": "start",
            "tool_executor": tool_executor,
            "extracted_relations": [],
            "document": document,
            "rel_info": rel_info
        }

        if self.verbose:
            print("\n" + "=" * 100)
            print(f"LangGraph ReAct Agent - 分析文档: {document.title}")
            print("=" * 100)

        # Main loop
        for i in range(self.max_iterations):
            if self.verbose:
                print(f"\n{'─' * 100}")
                print(f"第 {i+1}/{self.max_iterations} 轮")
                print(f"{'─' * 100}")

            # Agent node
            self.state = self.agent_node(self.state)

            # Routing decision
            next_step = self.should_continue(self.state)

            if self.verbose:
                print(f"\n📍 路由决策: {next_step}")

            if next_step == "tools":
                # Execute tools
                self.state = self.tools_node(self.state)
                # Continue to next iteration
                continue
            else:
                # End
                if self.verbose:
                    print("\n✅ Agent 完成任务")
                break

        # Parse extracted relations from final message
        final_message = self.state["messages"][-1].content
        extracted_relations = self._parse_relations(final_message)
        self.state["extracted_relations"] = extracted_relations

        return extracted_relations

    def _parse_relations(self, text: str) -> List[Dict]:
        """Parse extracted relations from text"""
        relations = []

        # Look for relation patterns
        # Format: 关系: entity1 --[relation]--> entity2 (证据句子: [1, 2])
        pattern = r'关系:\s*(.+?)\s*--\[(.+?)\]-->\s*(.+?)(?:\s*\(证据句子:.*?(\[[\d,\s]+\])\))?'

        matches = re.findall(pattern, text)

        for match in matches:
            head, rel, tail, evidence = match
            relation = {
                "head": head.strip(),
                "relation": rel.strip(),
                "tail": tail.strip(),
                "evidence": evidence.strip() if evidence else "[]"
            }
            relations.append(relation)

        return relations

    def get_results_summary(self) -> str:
        """Get summary of extraction results"""
        relations = self.state["extracted_relations"]

        if not relations:
            return "未提取到任何关系"

        summary = [f"共提取到 {len(relations)} 个关系:\n"]

        for i, rel in enumerate(relations, 1):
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
        agent = LangGraphReActAgent(max_iterations=8, verbose=True)

        print("\n" + "=" * 100)
        print("运行 LangGraph ReAct Agent")
        print("=" * 100)

        results = agent.run(doc, loader.rel_info, executor)

        print("\n" + "=" * 100)
        print("提取结果")
        print("=" * 100)
        print(agent.get_results_summary())

        print("\n" + "=" * 100)
        print("标准答案(部分)")
        print("=" * 100)
        for i, label in enumerate(doc.labels[:5], 1):
            head_name = doc.get_entity_name(label.head)
            tail_name = doc.get_entity_name(label.tail)
            rel_desc = loader.get_relation_description(label.relation)
            print(f"{i}. {head_name} --[{label.relation}: {rel_desc}]--> {tail_name}")
            print(f"   证据: {label.evidence}")
