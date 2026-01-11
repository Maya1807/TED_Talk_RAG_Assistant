"""
LLM client using LLMod.ai API.
Uses requests library in serverless for better compatibility.
"""
import os
import requests
from lib.config import LLMOD_API_KEY, LLMOD_BASE_URL, CHAT_MODEL, SYSTEM_PROMPT

# Check if we're in a serverless environment
IS_SERVERLESS = os.environ.get('VERCEL', '') != '' or os.environ.get('AWS_LAMBDA_FUNCTION_NAME', '') != ''


def _generate_with_requests(user_prompt: str, system_prompt: str) -> str:
    """Call chat API directly using requests library (for serverless compatibility)."""
    url = f"{LLMOD_BASE_URL}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLMOD_API_KEY}"
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 1
    }

    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]


def _generate_with_langchain(user_prompt: str, system_prompt: str) -> str:
    """Call chat API using LangChain OpenAI client (for local development)."""
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatOpenAI(
        api_key=LLMOD_API_KEY,
        base_url=LLMOD_BASE_URL,
        model=CHAT_MODEL,
        temperature=1,
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    response = llm.invoke(messages)
    return response.content


def generate_response(user_prompt: str, system_prompt: str = None) -> str:
    """
    Generate a response from the LLM.

    Args:
        user_prompt: The user's question with context
        system_prompt: Optional custom system prompt (uses default if not provided)

    Returns:
        The LLM's response text

    Raises:
        Exception: If LLM service is unavailable or authentication fails
    """
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT

    try:
        if IS_SERVERLESS:
            print(f"  [DEBUG] LLM using requests library")
            return _generate_with_requests(user_prompt, system_prompt)
        else:
            print(f"  [DEBUG] LLM using LangChain client")
            return _generate_with_langchain(user_prompt, system_prompt)
    except requests.exceptions.HTTPError as e:
        raise Exception(f"LLM API error: {e.response.status_code} - {e.response.text}") from e
    except Exception as e:
        raise Exception(f"Error generating LLM response: {str(e)}") from e

