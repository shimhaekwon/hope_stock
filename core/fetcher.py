"""
Stock Data Fetcher Module
- Fetches OHLCV data from yfinance
- Supports all Korean stocks using KRX format
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


class StockFetcher:
    """Korean stock data fetcher using yfinance"""
    
    # Major Korean stock tickers (can be extended)
    KOREAN_STOCKS = [
        "005930.KS",  # Samsung Electronics
        "000660.KS",  # SK Hynix
        "035420.KS",  # NAVER
        "051910.KS",  # LG Energy Solution
        "006400.KS",  # Samsung SDI
        "005490.KS",  # POSCO Holdings
        "035720.KS",  # Kakao
        "012330.KS",  # Hyundai Mobis
        "000270.KS",  # Kia
        "068270.KS",  # Celltrion
    ]
    
    def __init__(self):
        self.cache = {}
    
    def get_stock_list(self) -> list:
        """Return list of all available Korean stock tickers"""
        return self.KOREAN_STOCKS.copy()
    
    def fetch(
        self, 
        ticker: str, 
        period_days: int = 400
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data for a given ticker
        
        Args:
            ticker: Stock ticker (e.g., "005930.KS")
            period_days: Number of days to fetch (default: 400 = 1 year + buffer)
            
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume
            Returns None if fetch fails
        """
        try:
            stock = yf.Ticker(ticker)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=period_days)
            
            df = stock.history(start=start_date, end=end_date)
            
            if df.empty:
                print(f"[WARN] No data for {ticker}")
                return None
            
            # Reset index to have Date as column
            df = df.reset_index()
            
            # Rename columns to lowercase
            df.columns = [c.lower() if c != 'Date' else 'date' for c in df.columns]
            
            # Ensure required columns exist
            required = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required):
                print(f"[WARN] Missing columns for {ticker}: {df.columns.tolist()}")
                return None
            
            # Convert date to string for consistency
            df['date'] = df['date'].astype(str).str[:10]
            
            return df
            
        except Exception as e:
            print(f"[ERROR] Failed to fetch {ticker}: {e}")
            return None
    
    def fetch_multiple(
        self,
        tickers: list = None,
        period_days: int = 400
    ) -> dict:
        """
        Fetch data for multiple tickers
        
        Args:
            tickers: List of tickers (uses KOREAN_STOCKS if None)
            period_days: Number of days to fetch
            
        Returns:
            Dict of {ticker: DataFrame}
        """
        if tickers is None:
            tickers = self.KOREAN_STOCKS
            
        results = {}
        for ticker in tickers:
            df = self.fetch(ticker, period_days)
            if df is not None:
                results[ticker] = df
                
        return results


if __name__ == "__main__":
    import sys
    import json
    
    # Command line: python fetcher.py <ticker> <period_days>
    ticker = "005930.KS"
    period_days = 400
    
    if len(sys.argv) > 1:
        ticker = sys.argv[1]
    if len(sys.argv) > 2:
        period_days = int(sys.argv[2])
    
    fetcher = StockFetcher()
    df = fetcher.fetch(ticker, period_days)
    
    if df is not None:
        # Output as JSON for Node.js
        data = df.to_dict(orient='records')
        print(json.dumps(data, ensure_ascii=False))
    else:
        print(json.dumps([]))
