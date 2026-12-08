import os
from openai import OpenAI, AsyncOpenAI
from deepeval.models import DeepEvalBaseLLM


class GroqJudge(DeepEvalBaseLLM):
    """Uses a Groq model as the LLM-as-judge for DeepEval metrics."""

    def __init__(self, model: str = "openai/gpt-oss-20b"):
        settings = dict(api_key=os.environ["GROQ_API_KEY"],
                        base_url="https://api.groq.com/openai/v1")
        self.client = OpenAI(**settings)
        self.aclient = AsyncOpenAI(**settings)
        self.groq_model = model
        super().__init__(model)

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        r = self.client.chat.completions.create(
            model=self.groq_model, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        r = await self.aclient.chat.completions.create(
            model=self.groq_model, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content

    def get_model_name(self) -> str:
        return f"Groq {self.groq_model}"