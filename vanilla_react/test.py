"""
Test script for Vanilla ReAct Agent on DocRED dataset

This script runs comprehensive tests on the vanilla ReAct agent
for document-level relation extraction.
"""

import sys
import os
import json
import time
from typing import List, Dict

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.llm_client import HelloAgentsLLM
from shared.data_loader import DocREDLoader, Document
from shared.tools import ToolExecutor, RelationExtractionTools
from vanilla_react.agent import VanillaReActAgent


def setup_tools(document: Document, rel_info: Dict[str, str]) -> ToolExecutor:
    """Setup tool executor with all relation extraction tools"""
    re_tools = RelationExtractionTools(document, rel_info)
    executor = ToolExecutor()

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

    return executor


def run_single_test(doc: Document, loader: DocREDLoader, llm: HelloAgentsLLM, max_steps: int = 8):
    """Run agent on a single document"""
    print("\n" + "=" * 100)
    print(f"测试文档: {doc.title}")
    print("=" * 100)

    # Setup tools for this document
    executor = setup_tools(doc, loader.rel_info)

    # Create agent
    agent = VanillaReActAgent(llm, executor, max_steps=max_steps, verbose=True)

    # Run extraction
    start_time = time.time()
    results = agent.run(doc, loader.rel_info)
    elapsed_time = time.time() - start_time

    # Print results
    print("\n" + "=" * 100)
    print("提取结果")
    print("=" * 100)
    print(agent.get_results_summary())

    print("\n" + "=" * 100)
    print("标准答案")
    print("=" * 100)
    print(f"文档中共有 {len(doc.labels)} 个标注关系:\n")

    for i, label in enumerate(doc.labels[:10], 1):  # Show first 10
        head_name = doc.get_entity_name(label.head)
        tail_name = doc.get_entity_name(label.tail)
        rel_desc = loader.get_relation_description(label.relation)
        print(f"{i}. {head_name} --[{label.relation}: {rel_desc}]--> {tail_name}")
        print(f"   证据句子: {label.evidence}")

    if len(doc.labels) > 10:
        print(f"\n... 还有 {len(doc.labels) - 10} 个关系")

    print("\n" + "=" * 100)
    print(f"执行时间: {elapsed_time:.2f} 秒")
    print("=" * 100)

    return {
        "title": doc.title,
        "extracted_count": len(results),
        "ground_truth_count": len(doc.labels),
        "elapsed_time": elapsed_time,
        "extracted_relations": results
    }


def run_batch_test(num_samples: int = 3, max_steps: int = 8):
    """Run agent on multiple documents"""
    print("\n" + "=" * 100)
    print(f"批量测试: {num_samples} 个文档")
    print("=" * 100)

    # Initialize components
    llm = HelloAgentsLLM()
    loader = DocREDLoader()

    # Load documents
    print(f"\n加载 {num_samples} 个样本文档...")
    docs = loader.load_dataset(split="dev", max_samples=num_samples)

    all_results = []

    for i, doc in enumerate(docs, 1):
        print(f"\n{'#' * 100}")
        print(f"# 文档 {i}/{num_samples}")
        print(f"{'#' * 100}")

        result = run_single_test(doc, loader, llm, max_steps=max_steps)
        all_results.append(result)

        # Save intermediate results
        save_results(all_results, f"results/vanilla_react/batch_test_{num_samples}.json")

    # Print summary
    print("\n" + "=" * 100)
    print("批量测试总结")
    print("=" * 100)

    total_extracted = sum(r["extracted_count"] for r in all_results)
    total_ground_truth = sum(r["ground_truth_count"] for r in all_results)
    total_time = sum(r["elapsed_time"] for r in all_results)

    print(f"测试文档数: {len(all_results)}")
    print(f"提取关系总数: {total_extracted}")
    print(f"标注关系总数: {total_ground_truth}")
    print(f"总执行时间: {total_time:.2f} 秒")
    print(f"平均每文档时间: {total_time/len(all_results):.2f} 秒")

    return all_results


def save_results(results: List[Dict], filepath: str):
    """Save results to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n💾 结果已保存到: {filepath}")


def main():
    """Main test function"""
    print("=" * 100)
    print("Vanilla ReAct Agent 测试程序")
    print("=" * 100)

    # Test configuration
    test_mode = input("\n选择测试模式 (1: 单文档测试, 2: 批量测试): ").strip()

    if test_mode == "1":
        # Single document test
        llm = HelloAgentsLLM()
        loader = DocREDLoader()

        doc_index = int(input("请输入文档索引 (默认0): ").strip() or "0")
        max_steps = int(input("最大推理步数 (默认8): ").strip() or "8")

        doc = loader.get_sample_document(split="dev", index=doc_index)

        if doc:
            result = run_single_test(doc, loader, llm, max_steps=max_steps)
            save_results([result], f"results/vanilla_react/single_test_{doc_index}.json")
        else:
            print(f"错误: 无法加载索引为 {doc_index} 的文档")

    elif test_mode == "2":
        # Batch test
        num_samples = int(input("请输入测试文档数量 (默认3): ").strip() or "3")
        max_steps = int(input("最大推理步数 (默认8): ").strip() or "8")

        results = run_batch_test(num_samples=num_samples, max_steps=max_steps)

    else:
        print("无效的测试模式")


if __name__ == "__main__":
    main()
