import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def fetch_repos(username: str) -> list[dict]:
    """Fetch public repositories for a GitHub user and return key stats.
    Args: username: GitHub username
    """
    clean_username = username.strip()
    url = f"https://api.github.com/users/{clean_username}/repos"
    params = {"per_page": 100}
    try:
        response = requests.get(url, params=params, timeout=20)
    except requests.RequestException as error:
        print("Network error while fetching repos:", error)
        return []
    if response.status_code != 200:
        print("Could not fetch repos. Status code:", response.status_code)
        return []

    data = response.json()
    if type(data) is not list:
        return []

    compact_repos = []
    for repo in data:
        compact_repos.append({
            "name": repo.get("name", "unknown"),
            "language": repo.get("language") or "None",
            "stars": repo.get("stargazers_count", 0),
            "forks": repo.get("forks_count", 0),
        })
    compact_repos.sort(key=lambda item: item["stars"], reverse=True)
    return compact_repos[:10]


def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not found in .env.")
        return

    client = genai.Client(api_key=api_key)
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful GitHub repository analyst. Use tools when live GitHub data is needed.",
            tools=[fetch_repos],
        ),
    )

    print("GitHub Agent ready! Ask anything (type 'exit' to quit).\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "bye"}:
            print("Goodbye!")
            break

        response = chat.send_message(question)
        print("\nAgent:", response.text or "No response returned.")
        print()


if __name__ == "__main__":
    main()