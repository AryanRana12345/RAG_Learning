from dotenv import load_dotenv
from importlib.metadata import version
load_dotenv()

core_version = version("langchain-core")
lg_version = version("langgraph")
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI


print(f"LangChain-Core Version: {core_version}")
print(f"LangGraph Version: {lg_version}")

def main():
    llm = ChatGroq(model="openai/gpt-oss-20b")
    response = llm.invoke("Say 'Hello Master'")
    print(f"Response from OpenAI: {response}")

    llm_gemini = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)
    llm_response = llm_gemini.invoke("Say 'How can i help you sir?'")
    print(f"Response from Gemini: {llm_response}")

if __name__ == "__main__":
    main()