"""
Validator Module
- Compares predicted % with actual %
- Calculates similarity and filters techniques > 50%
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List


class Validator:
    """Validates prediction accuracy"""
    
    @staticmethod
    def calculate_actual_change(df: pd.DataFrame, day_offset: int = -1) -> float:
        """
        Calculate actual change % for a specific day
        
        Args:
            df: DataFrame with OHLCV data
            day_offset: -1 = last day, -2 = second to last, etc.
            
        Returns:
            Actual change percentage
        """
        if len(df) < 2:
            return 0.0
        
        current_idx = day_offset  # -1 means last row
        prev_idx = current_idx - 1
        
        if abs(prev_idx) > len(df):
            return 0.0
        
        current_close = df.iloc[current_idx]['close']
        prev_close = df.iloc[prev_idx]['close']
        
        if prev_close == 0:
            return 0.0
        
        change_pct = (current_close - prev_close) / prev_close * 100
        return change_pct
    
    @staticmethod
    def calculate_similarity(
        predicted: float, 
        actual: float,
        method: str = 'ratio'
    ) -> float:
        """
        Calculate similarity between predicted and actual
        
        Methods:
        - 'ratio': 1 - |pred - actual| / |actual|
        - 'direction': 1 if same direction, 0 otherwise
        - 'combined': weighted combination
        
        Returns:
            Similarity score (0 to 1, higher is better)
        """
        if method == 'direction':
            # Just check if direction matches
            if predicted == 0 or actual == 0:
                return 0.5
            return 1.0 if np.sign(predicted) == np.sign(actual) else 0.0
        
        elif method == 'ratio':
            if actual == 0:
                return 0.5 if abs(predicted) < 1 else 0.0
            
            # Handle opposite directions
            if np.sign(predicted) != np.sign(actual):
                # Wrong direction - similarity is low
                return max(0, 1 - abs(predicted - actual) / abs(actual)) * 0.3
            
            # Same direction - calculate ratio similarity
            ratio = abs(predicted) / abs(actual)
            similarity = 1 - abs(1 - ratio)
            return max(0, similarity)
        
        elif method == 'combined':
            # Weighted combination
            dir_sim = Validator.calculate_similarity(predicted, actual, 'direction')
            ratio_sim = Validator.calculate_similarity(predicted, actual, 'ratio')
            return 0.4 * dir_sim + 0.6 * ratio_sim
        
        return 0.0
    
    def validate(
        self,
        predictions: Dict[str, float],
        actual_change: float,
        threshold: float = 0.5
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        Validate predictions against actual change
        
        Args:
            predictions: Dict of {technique_name: predicted_change%}
            actual_change: Actual change percentage
            threshold: Minimum similarity to pass (0.5 = 50%)
            
        Returns:
            - Dict of {technique_name: similarity_score}
            - List of technique names that passed threshold
        """
        similarities = {}
        passed = []
        
        for technique, predicted in predictions.items():
            sim = self.calculate_similarity(predicted, actual_change)
            similarities[technique] = sim
            
            if sim >= threshold:
                passed.append(technique)
        
        return similarities, passed
    
    def rank_techniques(
        self,
        similarities: Dict[str, float]
    ) -> List[Tuple[str, float]]:
        """
        Rank techniques by similarity score
        
        Returns:
            Sorted list of (technique, similarity) tuples (highest first)
        """
        return sorted(similarities.items(), key=lambda x: x[1], reverse=True)


class StockValidator(Validator):
    """Extended validator for stock-specific analysis"""
    
    @staticmethod
    def get_training_data(
        df: pd.DataFrame, 
        days: int = 240
    ) -> pd.DataFrame:
        """
        Extract training data (last N days excluding last day)
        
        Args:
            df: Full DataFrame
            days: Number of days for training
            
        Returns:
            Training DataFrame
        """
        if len(df) <= 1:
            return df
        
        # Exclude last day for training
        train_df = df.iloc[-(days + 1):-1].copy()
        
        return train_df.reset_index(drop=True)
    
    @staticmethod
    def get_test_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract test data (last day)
        
        Args:
            df: Full DataFrame
            
        Returns:
            Test DataFrame (single row)
        """
        if len(df) < 2:
            return df
        
        return df.iloc[-1:].copy()
    
    @staticmethod
    def analyze_result(
        self,
        predictions: Dict[str, float],
        actual_change: float
    ) -> Dict:
        """
        Comprehensive analysis of prediction results
        """
        sims, passed = self.validate(predictions, actual_change)
        ranked = self.rank_techniques(sims)
        
        return {
            'actual_change': actual_change,
            'predictions': predictions,
            'similarities': sims,
            'passed_techniques': passed,
            'best_technique': ranked[0][0] if ranked else None,
            'best_similarity': ranked[0][1] if ranked else 0,
            'pass_rate': len(passed) / len(predictions) if predictions else 0
        }


def calculate_prediction_accuracy(
    predicted: float,
    actual: float
) -> Dict:
    """
    Calculate various accuracy metrics
    
    Returns:
        Dict with multiple accuracy metrics
    """
    # Direction accuracy
    direction_correct = np.sign(predicted) == np.sign(actual) if actual != 0 else False
    
    # Absolute error
    abs_error = abs(predicted - actual)
    
    # Percentage error (relative to actual)
    pct_error = abs_error / abs(actual) * 100 if actual != 0 else float('inf')
    
    # Similarity score
    similarity = 1 - min(abs_error / abs(actual), 1) if actual != 0 else 0
    
    return {
        'direction_correct': direction_correct,
        'absolute_error': abs_error,
        'percentage_error': pct_error,
        'similarity': similarity,
        'predicted': predicted,
        'actual': actual
    }


if __name__ == "__main__":
    # Test validator
    validator = Validator()
    
    # Test cases
    test_cases = [
        (2.0, 2.5, "similar direction, similar magnitude"),
        (2.0, -2.0, "opposite direction"),
        (1.0, 3.0, "same direction, different magnitude"),
        (0.0, 2.0, "predicted no change"),
    ]
    
    print("Validator Test Results:")
    print("-" * 60)
    
    for predicted, actual, desc in test_cases:
        sim = validator.calculate_similarity(predicted, actual)
        print(f"Pred: {predicted:+.1f}%, Actual: {actual:+.1f}% | {desc}")
        print(f"  Similarity: {sim:.2%}")
        print()
