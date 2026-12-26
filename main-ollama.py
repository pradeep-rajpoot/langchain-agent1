import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv(override=True)  # loads variables from the local .env file


def main() -> None:
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=0,
    )
    response = llm.invoke("what is the capital of London?")
    print(response.content)


if __name__ == "__main__":
    main()
