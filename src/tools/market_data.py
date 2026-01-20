import yfinance as yf

def get_stock_price(ticker: str) -> str:
    """
    Fetches the current market price for a given stock ticker.
    Args:
        ticker (str): The stock symbol (e.g., 'AAPL', 'GOOGL').
    Returns:
        str: A string containing the current price or an error message.
    """
    try:
        stock = yf.Ticker(ticker)
        # Use fast_info to get real-time price efficiently
        info = stock.fast_info
        current_price = info.last_price
        currency = info.currency
        
        if current_price is None:
            return f"Could not find price information for ticker: {ticker}"
            
        return f"The current price of {ticker.upper()} is {current_price:.2f} {currency}."
    
    except Exception as e:
        return f"Error fetching price for {ticker}: {str(e)}"

if __name__ == "__main__":
    # Test with a few popular stocks
    test_tickers = ["AAPL", "NVDA", "TSLA"]
    print("Testing Market Data Tool...\n")
    for t in test_tickers:
        print(get_stock_price(t))
