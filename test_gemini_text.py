import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

print("Testing simple text content...")
try:
    resp = client.models.generate_content(
        model="gemini-3.1-pro-preview",
        contents="Hello, reply in JSON with {'greeting': 'hello'}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )
    print("Success text:", resp.text)
except Exception as e:
    print("Error text:", type(e), e)
