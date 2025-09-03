with open("openai_key.txt", "r") as f:
    api_key = f.read().strip()

print(api_key)  # should start with "sk-"
