from langsmith import traceable
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
class TokenBudget:
    def __init__(self,max_tokens_per_request: int = 4000):
        self.max_per_request = max_tokens_per_request
        self.usage = {"total_input" : 0,"total_output" : 0,"requests" : 0}
    def estimate_tokens(self,text : str)->int:
        return int(len(text.split()))
    def check_budget(self,text:str)->tuple[bool,int]:
        tokens_requested = self.estimate_tokens(text)
        return tokens_requested <= self.max_per_request, tokens_requested
    def record_usage(self,input_tokens:int,output_tokens:int):
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1
    def get_stats(self)->dict:
        return{
            "total_tokens":self.usage["total_input"] + self.usage["total_output"],
            "avg_per_request": (
                (self.usage["total_input"] + self.usage["total_output"])/ max(self.usage["requests"],1)
            ),
        }
class BudgetedLLM:
    def __init__(self, max_tokens: int=4000):
        self.llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash",reasoning_effort="low")
        self.budget = TokenBudget(max_tokens_per_request=max_tokens)
    @traceable(name="budgeted_invoke")
    def invoke(self,query: str)->str:
        within_budget, tokens = self.budget.check_budget(query)
        if not within_budget:
            raise ValueError(
                f"Query Exceeded Token Budget: {tokens} > {self.budget.max_per_request}"
            )
        response = self.llm.invoke(query)
        result = response.text
        output_tokens = self.budget.estimate_tokens(result)
        self.budget.record_usage(tokens, output_tokens)
        return result
    def get_stats(self)->dict:
        return self.budget.get_stats()

def demo_token_budgeting():
    llm = BudgetedLLM(max_tokens=100)
    queries = [
        "What is AI?",
        "Explain " + "very "*100 + "complex topic",
    ]
    for query in queries:
        try:
            result = llm.invoke(query)
            print(f"{query[:40]}... -> {result[:30]}...")
        except ValueError as e:
            print(f"{query[:40]}... -> {e}")
    print(f"\nUsage: {llm.get_stats()}")
if __name__ == "__main__":
    demo_token_budgeting()

