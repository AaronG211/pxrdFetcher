import os
import sys
from openai import OpenAI
from dotenv import load_dotenv

def main():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-5.2-pro")
    
    if not api_key:
        print("OPENAI_API_KEY not set.")
        sys.exit(1)
        
    client = OpenAI(api_key=api_key)
    print(f"Testing model: {model}")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello, are you gpt-5.2-pro?"}],
            max_tokens=50
        )
        print("Success! Response from model:")
        print(response.choices[0].message.content)
    except Exception as e:
        print(f"Error calling model {model}: {e}")

if __name__ == "__main__":
    main()
