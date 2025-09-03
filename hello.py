from google.generativeai import client

client.configure(api_key="GOOGLE_API_KEY")
response = client.generate_text(prompt="Hello, world!")
print(response)
