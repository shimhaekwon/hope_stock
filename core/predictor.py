"""
Main Predictor Orchestrator
- Coordinates data fetching, analysis, validation
- Implements the complete workflow:
  1. Fetch 1 year data
  2. Extract 240 days for training
  3. Apply each technique individually
  4. Compare with last day actual
  5. Filter techniques with >50% similarity
  6. Predict next day using filtered techniques
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime

from core.fetcher import StockFetcher
from analyzers.engine import get_all_analyzers, run_analysis
from core.validator import Validator, StockValidator


class StockPredictor:
    """
    Main orchestrator for stock prediction workflow
    
    Workflow:
    1. Fetch 1 year + 1 day of data
    2. Use last 240 days for analysis (training period)
    3. Last day = ground truth for validation
    4. Apply each technique individually
    5. Compare predictions with actual
    6. Filter techniques with >50% similarity
    7. Use filtered techniques to predict next day
    """
    
    def __init__(
        self,
        training_days: int = 240,
        similarity_threshold: float = 0.5
    ):
        self.training_days = training_days
        self.similarity_threshold = similarity_threshold
        self.fetcher = StockFetcher()
        self.validator = StockValidator()
        
    def predict(
        self, 
        ticker: str,
        verbose: bool = True
    ) -> Dict:
        """
        Run complete prediction workflow
        
        Args:
            ticker: Stock ticker (e.g., "005930.KS")
            verbose: Print progress
            
        Returns:
            Dict with complete analysis results
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Predicting for: {ticker}")
            print(f"{'='*60}")
        
        # Step 1: Fetch data (1 year + buffer)
        if verbose:
            print("\n[1/6] Fetching data...")
        
        df = self.fetcher.fetch(ticker, period_days=400)
        if df is None or len(df) < self.training_days + 10:
            return {'error': 'Insufficient data', 'ticker': ticker}
        
        if verbose:
            print(f"  Fetched {len(df)} days of data")
        
        # Step 2: Split into training and test
        if verbose:
            print("\n[2/6] Splitting data...")
        
        # Training: last 240 days EXCLUDING last day
        train_df = df.iloc[-(self.training_days + 1):-1].reset_index(drop=True)
        # Test: last day (for validation)
        test_df = df.iloc[-1:]
        
        # Get actual change for last day (vs previous day)
        actual_change = self.validator.calculate_actual_change(df, day_offset=-1)
        
        if verbose:
            print(f"  Training days: {len(train_df)}")
            print(f"  Test day: {df.iloc[-1]['date']}")
            print(f"  Actual change: {actual_change:+.2f}%")
        
        # Step 3: Run all analyzers on training data
        if verbose:
            print("\n[3/6] Running technical analysis...")
        
        train_analyzed, predictions = run_analysis(train_df)
        
        if verbose:
            print(f"  Applied {len(predictions)} techniques")
        
        # Step 4: Validate predictions against actual
        if verbose:
            print("\n[4/6] Validating predictions...")
        
        similarities, passed = self.validator.validate(
            predictions, 
            actual_change,
            threshold=self.similarity_threshold
        )
        
        if verbose:
            print(f"  Techniques >{self.similarity_threshold*100:.0f}% similarity: {len(passed)}")
        
        # Step 5: Get best techniques
        if verbose:
            print("\n[5/6] Selecting best techniques...")
        
        ranked = self.validator.rank_techniques(similarities)
        
        if verbose:
            print("  Top 5 techniques:")
            for name, sim in ranked[:5]:
                status = "PASS" if sim >= self.similarity_threshold else "FAIL"
                print(f"    {name}: {sim*100:.1f}% [{status}]")
        
        # Step 6: Predict next day using passed techniques
        if verbose:
            print("\n[6/6] Predicting next day...")
        
        # Run analysis on full data (including last day)
        full_analyzed, next_predictions = run_analysis(df)
        
        # Filter to only passed techniques
        final_predictions = {
            name: next_predictions.get(name, 0)
            for name in passed
        }
        
        # Calculate final prediction (average of passed techniques)
        if final_predictions:
            next_day_prediction = np.mean(list(final_predictions.values()))
        else:
            next_day_prediction = 0
        
        if verbose:
            if final_predictions:
                print(f"  Passed techniques: {', '.join(passed)}")
                print(f"  Next day prediction: {next_day_prediction:+.2f}%")
            else:
                print("  No techniques passed threshold!")
        
        # Compile results
        result = {
            'ticker': ticker,
            'last_date': df.iloc[-1]['date'],
            'last_close': df.iloc[-1]['close'],
            'actual_change': actual_change,
            'training_days': len(train_df),
            'all_predictions': predictions,
            'all_similarities': similarities,
            'passed_techniques': passed,
            'ranked_techniques': ranked,
            'best_technique': ranked[0][0] if ranked else None,
            'best_similarity': ranked[0][1] if ranked else 0,
            'next_day_prediction': next_day_prediction,
            'prediction_direction': 'UP' if next_day_prediction > 0 else 'DOWN' if next_day_prediction < 0 else 'FLAT'
        }
        
        return result
    
    def predict_multiple(
        self,
        tickers: List[str],
        verbose: bool = False
    ) -> List[Dict]:
        """
        Run prediction for multiple tickers
        
        Args:
            tickers: List of stock tickers
            verbose: Print progress
            
        Returns:
            List of result dicts
        """
        results = []
        
        for ticker in tickers:
            try:
                result = self.predict(ticker, verbose=verbose)
                results.append(result)
            except Exception as e:
                print(f"[ERROR] {ticker}: {e}")
                results.append({'ticker': ticker, 'error': str(e)})
        
        return results
    
    def get_summary(
        self,
        results: List[Dict]
    ) -> pd.DataFrame:
        """
        Create summary DataFrame from results
        """
        records = []
        
        for r in results:
            if 'error' not in r:
                records.append({
                    'ticker': r['ticker'],
                    'last_date': r['last_date'],
                    'actual_change': r['actual_change'],
                    'best_technique': r['best_technique'],
                    'best_similarity': r['best_similarity'],
                    'passed_count': len(r['passed_techniques']),
                    'next_day_prediction': r['next_day_prediction'],
                    'direction': r['prediction_direction']
                })
        
        return pd.DataFrame(records)


def print_result(result: Dict):
    """Pretty print a single result"""
    print(f"\n{'='*50}")
    print(f"Result: {result.get('ticker', 'N/A')}")
    print(f"{'='*50}")
    
    if 'error' in result:
        print(f"ERROR: {result['error']}")
        return
    
    print(f"Last Date: {result['last_date']}")
    print(f"Last Close: {result['last_close']:,.0f}")
    print(f"Actual Change: {result['actual_change']:+.2f}%")
    print(f"\nBest Technique: {result['best_technique']} ({result['best_similarity']*100:.1f}%)")
    print(f"Passed Techniques: {len(result['passed_techniques'])}")
    
    if result['passed_techniques']:
        print(f"  -> {', '.join(result['passed_techniques'])}")
    
    print(f"\n*** Next Day Prediction: {result['next_day_prediction']:+.2f}% ({result['prediction_direction']}) ***")


if __name__ == "__main__":
    import sys
    import json
    
    # Command line: python predictor.py <ticker> <training_days> <threshold>
    ticker = "005930.KS"
    training_days = 240
    threshold = 0.5
    
    if len(sys.argv) > 1:
        ticker = sys.argv[1]
    if len(sys.argv) > 2:
        training_days = int(sys.argv[2])
    if len(sys.argv) > 3:
        threshold = float(sys.argv[3])
    
    predictor = StockPredictor(training_days=training_days, similarity_threshold=threshold)
    result = predictor.predict(ticker, verbose=False)
    
    # Output as JSON for Node.js
    print(json.dumps(result, ensure_ascii=False, default=str))
