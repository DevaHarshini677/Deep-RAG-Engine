
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key is missing")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

print("Gemini client initialized successfully")

# List available generation models
print("\nAvailable generation models:")

for model in client.models.list():
    if "generateContent" in (
        model.supported_actions or []
    ):
        print(model.name)

print("\nGEMINI API CONNECTION TEST PASSED")
