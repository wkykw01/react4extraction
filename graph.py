# 手写ReAct Agent
# 安装：pip install langchain langchain-ollama

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import Dict, List, Any, Optional
import re
import time
from llm_client import HelloAgentsLLM
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),   # 指向 OpenAI 兼容服务
    model=os.getenv("LLM_MODEL_ID"),        # 或你的模型ID
    temperature=0
)
class MiniReActAgent:
    """手写ReAct Agent"""

    def __init__(self):
        self.model = llm
        self.tools = {
            "time": self._get_time,
            "calc": self._calculate,
            "search": self._search,
        }
        # 状态管理
        self.state = {
            "messages": [],
            "current_step": "start",
            "tool_results": {},
            "reasoning": ""
        }

    def _get_time(self, param=""):
        """获取当前时间"""
        import datetime
        now = datetime.datetime.now()
        return f"现在是{now.strftime('%Y年%m月%d日 %H:%M')}"

    def _calculate(self, expression: str):
        """安全计算表达式"""
        try:
            if not re.match(r'^[0-9+\-*/.() ]+$', expression):
                return "计算错误：表达式包含非法字符"
            return str(eval(expression))
        except:
            return "计算错误：表达式无效"

    def _search(self, query: str):
        """模拟搜索功能"""
        return f"关于'{query}'的搜索结果..."

    def should_continue(self, state: Dict) -> str:
        """条件路由"""
        last_message = state["messages"][-1] if state["messages"] else None

        # 检查AI回复中是否包含工具调用
        if isinstance(last_message, AIMessage):
            content = last_message.content
            if "工具:" in content and "参数:" in content:
                return "tools"  # 需要工具
        return "end"  # 直接结束

    def agent_node(self, state: Dict) -> Dict:
        """Agent节点"""
        # 构建工具描述 - 让AI知道有哪些工具可用
        tool_descriptions = []
        for tool_name, tool_func in self.tools.items():
            if tool_name == "time":
                tool_descriptions.append("time: 获取当前时间(无需参数)")
            elif tool_name == "calc":
                tool_descriptions.append("calc: 计算数学表达式(需要表达式参数)")
            elif tool_name == "search":
                tool_descriptions.append("search: 搜索信息(需要搜索关键词)")

        # 构建提示词
        last_message = state["messages"][-1].content

        # 检查是否有工具执行结果
        if "工具执行结果:" in last_message:
            # 基于工具结果继续推理
            prompt = (
                f"用户问题: {state['messages'][0].content}\n"
                f"工具执行结果: {last_message}\n\n"
                "请基于工具执行结果回答用户问题。\n"
                "如果还需要更多信息，请回答: 工具: [工具名] 参数: [参数]\n"
                "如果信息足够，请直接回答用户问题。\n"
            )
        else:
            # 初始推理
            prompt = (
                f"用户问题: {last_message}\n\n"
                f"可用工具: {', '.join(tool_descriptions)}\n\n"
                "请分析问题并决定是否需要使用工具。\n"
                "如果需要工具，请回答: 工具: [工具名] 参数: [参数]\n"
                "注意：time工具无需参数，直接写\"工具: time 参数: 无\"\n"
                "如果不需要工具，请直接回答用户问题。\n"
            )

        # 调用模型
        response = self.model.invoke([HumanMessage(content=prompt)])
        text = response.content
        print("这是模型的输出：", text)

        # 更新状态
        new_state = state.copy()
        new_state["messages"] = state["messages"] + [AIMessage(content=text)]
        new_state["current_step"] = "agent"

        return new_state

    def tools_node(self, state: Dict) -> Dict:
        """Tools节点"""
        last_message = state["messages"][-1]

        if isinstance(last_message, AIMessage):
            content = last_message.content

            # 解析工具调用
            if "工具:" in content and "参数:" in content:
                # 提取工具名和参数
                tool_match = re.search(r'工具:\s*(\w+)', content)
                param_match = re.search(r'参数:\s*(.+)', content)

                if tool_match and param_match:
                    tool_name = tool_match.group(1)
                    param = param_match.group(1).strip()

                    # 执行工具
                    if tool_name in self.tools:
                        # 处理time工具的无参数调用
                        if tool_name == "time" and (param == "无" or param == "" or param == "[]"):
                            result = self.tools[tool_name]("")
                        else:
                            result = self.tools[tool_name](param)

                        # 更新状态
                        new_state = state.copy()
                        new_state["messages"] = state["messages"] + [
                            AIMessage(content=f"工具执行结果: {result}")
                        ]
                        new_state["current_step"] = "tools"
                        return new_state

        return state

    def react_cycle(self, question: str):
        """ReAct核心循环"""
        print(f"用户问题: {question}")

        # 初始化状态
        self.state = {
            "messages": [HumanMessage(content=question)],
            "current_step": "start",
            "tool_results": {},
            "reasoning": ""
        }

        # 执行循环
        max_iterations = 5
        for i in range(max_iterations):
            print(f"\n--- 第{i+1}轮执行 ---")

            # 1. Agent节点
            self.state = self.agent_node(self.state)
            print(f"Agent推理: {self.state['messages'][-1].content}")

            # 2. 条件路由
            next_step = self.should_continue(self.state)
            print(f"路由决策: {next_step}")

            if next_step == "tools":
                # 3. Tools节点
                self.state = self.tools_node(self.state)
                print(f"工具执行结果: {self.state['messages'][-1].content}")
                print(f"所有消息: {self.state['messages']}")
                # 4. 继续下一轮推理
                continue
            else:
                # 5. 结束
                print("执行完成")
                break

        return self.state["messages"][-1].content


# 使用示例
if __name__ == "__main__":
    agent = MiniReActAgent()

    # 测试不同场景
    agent.react_cycle("现在几点了？")
    print("\n" + "=" * 50 + "\n")
    agent.react_cycle("计算 15 + 27")
    print("\n" + "=" * 50 + "\n")
    agent.react_cycle("什么是人工智能？")