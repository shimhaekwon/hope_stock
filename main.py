"""
Hope Stock Prediction System - Main Entry Point

Usage:
    python main.py                    # Run with default stocks
    python main.py --ticker 005930.KS # Run with specific ticker
    python main.py --list             # Show available stocks
"""

import sys
import argparse
from core.predictor import StockPredictor, print_result
from core.fetcher import StockFetcher


def main():
    parser = argparse.ArgumentParser(description='Hope Stock Prediction System')
    parser.add_argument('--ticker', type=str, help='Single stock ticker (e.g., 005930.KS)')
    parser.add_argument('--list', action='store_true', help='List available Korean stocks')
    parser.add_argument('--all', action='store_true', help='Run prediction on all available stocks')
    parser.add_argument('--days', type=int, default=240, help='Training days (default: 240)')
    parser.add_argument('--threshold', type=float, default=0.5, help='Similarity threshold (default: 0.5)')
    
    args = parser.parse_args()
    
    fetcher = StockFetcher()
    predictor = StockPredictor(
        training_days=args.days, 
        similarity_threshold=args.threshold
    )
    
    if args.list:
        print("\nAvailable Korean Stocks:")
        print("-" * 40)
        for ticker in fetcher.get_stock_list():
            print(f"  {ticker}")
        return
    
    if args.ticker:
        # Single ticker
        result = predictor.predict(args.ticker, verbose=True)
        print_result(result)
        
    elif args.all:
        # All stocks
        tickers = fetcher.get_stock_list()
        print(f"\nRunning predictions for {len(tickers)} stocks...")
        
        results = predictor.predict_multiple(tickers, verbose=False)
        
        # Print summary
        summary = predictor.get_summary(results)
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(summary.to_string(index=False))
        
        # Print details for each
        print("\n" + "="*80)
        print("DETAILED RESULTS")
        print("="*80)
        for r in results:
            if 'error' not in r:
                print_result(r)
            else:
                print(f"\n{r['ticker']}: ERROR - {r['error']}")
    
    else:
        # Default: run Samsung Electronics
        print("\nNo ticker specified. Running with default: 005930.KS (Samsung Electronics)")
        result = predictor.predict("005930.KS", verbose=True)
        print_result(result)


if __name__ == "__main__":
    main()
