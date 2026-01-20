import os
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables
load_dotenv()

def search_web(query: str) -> str:
    """
    Performs a web search using the Tavily API to find recent information or news.
    Args:
        query (str): The search query.
    Returns:
        str: A concatenated string of search results or an error message.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY not found in environment variables."

    try:
        tavily = TavilyClient(api_key=api_key)
        # Search for context and include the content of the pages
        response = tavily.search(query=query, search_depth="basic", max_results=3)
        
        results = []
        for result in response.get('results', []):
            title = result.get('title', 'No Title')
            content = result.get('content', 'No Content')
            url = result.get('url', 'No URL')
            results.append(f"Title: {title}\nURL: {url}\nContent: {content}\n")
        
        if not results:
            return f"No relevant search results found for: {query}"
            
        return "\n---\n".join(results)
    
    except Exception as e:
        return f"Error during web search: {str(e)}"

if __name__ == "__main__":
    # Test search with a financial query
    test_query = "Recent stock performance of Nvidia"
    print(f"Testing Web Search Tool with query: '{test_query}'...\n")
    search_results = search_web(test_query)
    print(search_results)
