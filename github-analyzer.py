import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
from dotenv import load_dotenv
from google import genai

load_dotenv()


def fetch_repos(username):
    clean_username = username.strip()
    url = "https://api.github.com/users/" + clean_username + "/repos"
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

    return data


def build_summary_df(repos):
    table_rows = []

    for repo in repos:
        repo_name = repo.get("name", "unknown")

        repo_language = repo.get("language")
        if repo_language is None:
            repo_language = "None"

        star_count = repo.get("stargazers_count", 0)
        fork_count = repo.get("forks_count", 0)

        row = {
            "name": repo_name,
            "language": repo_language,
            "stars": star_count,
            "forks": fork_count,
        }
        table_rows.append(row)

    df = pd.DataFrame(table_rows)

    if df.empty:
        return df

    sorted_df = df.sort_values(by="stars", ascending=False)
    reset_df = sorted_df.reset_index(drop=True)
    return reset_df


def plot_top_repos(summary_df, username):
    top_repos = summary_df.head(10)
    repo_names = top_repos["name"]
    star_counts = top_repos["stars"]

    plt.figure(figsize=(10, 5))
    plt.bar(repo_names, star_counts)
    plt.title("Top Repositories by Stars - " + username.strip())
    plt.xlabel("Repository Name")
    plt.ylabel("Stars")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("top_repos.png")
    plt.show()


def get_ai_summary(summary_df, username):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "AI summary skipped (GEMINI_API_KEY not found in .env)."

    clean_user = username.strip()
    total_repos = len(summary_df)
    total_stars = int(summary_df["stars"].sum())
    total_forks = int(summary_df["forks"].sum())
    top_languages = summary_df["language"].value_counts().head(3).to_dict()
    top_repo_name = summary_df.loc[0, "name"]
    top_repo_stars = int(summary_df.loc[0, "stars"])

    prompt = (
        "Summarize this GitHub user's repositories in 3 short bullet points:\n"
        "Username: " + clean_user + "\n"
        "Total repos: " + str(total_repos) + "\n"
        "Total stars: " + str(total_stars) + "\n"
        "Total forks: " + str(total_forks) + "\n"
        "Top languages: " + str(top_languages) + "\n"
        "Most starred repo: "
        + str(top_repo_name)
        + " ("
        + str(top_repo_stars)
        + " stars)"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        if response.text:
            return response.text.strip()
        return "No summary text returned by Gemini."
    except Exception as error:
        return "AI summary failed: " + str(error)


def main():
    username = input("Enter GitHub username: ")
    repos = fetch_repos(username)
    summary_df = build_summary_df(repos)

    if summary_df.empty:
        print("No repository data to show.")
        return

    print()
    print("Total repositories found:", len(summary_df))
    print()
    top_table = summary_df[["name", "language", "stars", "forks"]].head(10)
    print(top_table)
    plot_top_repos(summary_df, username)
    print()
    print("--- AI Profile Summary ---")
    ai_text = get_ai_summary(summary_df, username)
    print(ai_text)


if __name__ == "__main__":
    main()
