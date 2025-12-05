from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
load_dotenv()
import os
llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),   # 指向 OpenAI 兼容服务
    model=os.getenv("LLM_MODEL_ID"),        # 或你的模型ID
    temperature=0
)
print(os.getenv("LLM_API_KEY"))
print(os.getenv("LLM_BASE_URL"))
print(os.getenv("LLM_MODEL_ID"))
resp = llm.stream([HumanMessage(content="Hello, how are you?")])
for chunk in resp:
    print(chunk.content, end="", flush=True)
print()