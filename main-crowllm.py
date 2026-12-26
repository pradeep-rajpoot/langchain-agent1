import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)  # loads variables from the local .env file


def main() -> None:
    api_key = os.getenv("CROWLLM_API_KEY")
    base_url = os.getenv("CROWLLM_BASE_URL")
    model = os.getenv("CROWLLM_MODEL")
    missing = [
        name
        for name, value in (
            ("CROWLLM_API_KEY", api_key),
            ("CROWLLM_BASE_URL", base_url),
            ("CROWLLM_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)}")

    # crow-llm exposes an OpenAI-compatible API, so ChatOpenAI works with a custom base_url.
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_retries=3,
    )
    response = llm.invoke("Say hello world in one short sentence.")
    print(response.content)


if __name__ == "__main__":
    main()
