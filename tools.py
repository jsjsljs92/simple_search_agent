import re
from urllib.parse import quote

import requests
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime


def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"


def search_web(query: str, max_results: int = 3) -> str:
    q = quote(query)
    url = f"https://duckduckgo.com/html/?q={q}"
    try:
        response = requests.get(url, timeout=20, headers={
                                "User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"Search request failed: {exc}"

    matches = []
    for item in re.findall(r'<a rel="nofollow" class="result-link" href="(.*?)">(.*?)</a>', response.text):
        href, title = item
        if href.startswith("/l/?uddg="):
            continue
        matches.append(f"{title.strip()} -> {href}")
        if len(matches) >= max_results:
            break

    if not matches:
        return "No search results found."
    return "\n".join(matches)


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file.",
)

search_tool = Tool(
    name="search",
    func=search_web,
    description="Search the web for information using DuckDuckGo HTML results.",
)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
