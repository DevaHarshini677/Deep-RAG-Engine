
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


class GeminiLLM:

    def __init__(self, model_name=None):

        load_dotenv()

        self.api_key = os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("Gemini API key is missing")

        self.model_name = model_name or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(
            api_key=self.api_key
        )

    def generate(self, prompt):

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=2048
            )
        )

        if not response.text:
            raise RuntimeError(
                "Gemini returned an empty response"
            )

        return response.text.strip()

    def get_model_name(self):

        return self.model_name
