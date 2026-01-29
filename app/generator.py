from openai import OpenAI
from typing import List, Tuple
from config import GROK_API_KEY, LLM_MODEL_NAME, XAI_BASE_URL

class Generator:
    def __init__(self):
        self.client = OpenAI(
            api_key=GROK_API_KEY,
            base_url=XAI_BASE_URL
        )
        self.model = LLM_MODEL_NAME


    def generate_answer(self, query: str, context_docs: List[str]) -> str:
        """
        Generates an answer based on the provided context.
        """
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_docs)])
        
        prompt = f"""You are a helpful assistant. Use the following context to answer the user's question.
If the answer is not in the context, say you don't know based on the provided information.

Context:
{context}

Question: {query}

Answer:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {str(e)}"
