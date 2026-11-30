import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from concurrent.futures import ThreadPoolExecutor
load_dotenv()
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("AI_API_KEY") )
# 1. ROUTING
class Route(BaseModel):
    category: Literal["billing", "tech", "other"] = Field(
        description="Choose the correct support category")
router = llm.with_structured_output(Route)
message = "My payment was deducted but my subscription is not activated."
route = router.invoke(message)
print("\nROUTING")
print("Request:", message)
print("Category:", route.category)
# 2. PARALLELIZATION
def check_security():
    return "Security: No major security issue found."
def check_style():
    return "Style: Code formatting can be improved."
def check_performance():
    return "Performance: Code can be optimized."
print("\nPARALLELIZATION")
with ThreadPoolExecutor() as executor:
    results = list(executor.map(
        lambda task: task(),
        [check_security, check_style, check_performance]))
for result in results:
    print(result)
# 3. PROMPT CHAINING
print("\nPROMPT CHAINING ")
issue = "My laptop is not connecting to the college Wi-Fi."
step1 = llm.invoke(
    f"Extract the main issue in one short sentence: {issue}")
print("Step 1 - Extracted issue:")
print(step1.content)
step2 = llm.invoke(
    f"Write a short and polite support reply using only this issue: {step1.content}")
print("\nStep 2 - Final reply:")
print(step2.content)