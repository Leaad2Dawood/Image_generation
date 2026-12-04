import os

from langchain_tavily import TavilySearch


TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if TAVILY_API_KEY:
    web_search_tool = TavilySearch(
        max_results=5,
        topic="general",
        search_depth="basic",
        include_answer=True,
        tavily_api_key=TAVILY_API_KEY
    )
else:
    web_search_tool = None