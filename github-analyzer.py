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


def ask_agent(question: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY not found in .env."

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=question,
        config=types.GenerateContentConfig(
            tools=[fetch_repos],
        ),
    )
    return response.text or "No response returned."


def main():
    question = input("Ask about a GitHub user: ")
    print(ask_agent(question))


if __name__ == "__main__":
    main()