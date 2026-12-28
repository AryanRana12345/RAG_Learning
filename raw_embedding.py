# import os
# from dotenv import load_dotenv
# from langchain_groq import ChatGroq
# load_dotenv()
# client = ChatGroq(api_key=os.getenv("GROQ_API_KEY"))
# conversations = client.chat.completions.create(
#     model="gpt-oss-20b",
#     messages=[
#         {"role":"system","content":"You are a helpful assisstant."},
#         {"role":"user","content":"What is the capital of France?"},
#     ],
# )
# print(conversations.choices[0].message.content)
from dotenv import load_dotenv
from google import genai
load_dotenv()
client = genai.Client()
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents="What is the capital of France?",
)

vector = response.embeddings[0].values
print("Vector length: ", len(vector))
print("Vector: ", vector)