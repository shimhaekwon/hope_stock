"""
Technical Analysis Engine
- Implements 9 technical indicators
- Each indicator calculates predicted rise/fall % separately
- Designed for the stock prediction workflow
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from abc import ABC, abstractmethod


class BaseAnalyzer(ABC):
    """Base class for all technical analyzers"""
    
    @abstractmethod
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicator values"""
        pass
    
    @abstractmethod
    def predict(self, df: pd.DataFrame) -> float:
        """
        Predict rise/fall % based on indicator
        Returns: predicted change percentage
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return analyzer name"""
        pass


class SMAAnalyzer(BaseAnalyzer):
    """Simple Moving Average Analyzer"""
    
    def __init__(self, short_period: int = 5, long_period: int = 20):
        self.short_period = short_period
        self.long_period = long_period
    
    @property
    def name(self) -> str:
        return f"SMA_{self.short_period}_{self.long_period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[f'sma_{self.short_period}'] = df['close'].rolling(window=self.short_period).mean()
        df[f'sma_{self.long_period}'] = df['close'].rolling(window=self.long_period).mean()
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on price vs SMA and SMA crossover"""
        if len(df) < self.long_period:
            return 0.0
        
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last
        
        # Current prices
        current_price = last['close']
        sma_short = last.get(f'sma_{self.short_period}', current_price)
        sma_long = last.get(f'sma_{self.long_period}', current_price)
        
        # Previous SMA values
        prev_sma_short = prev.get(f'sma_{self.short_period}', sma_short)
        prev_sma_long = prev.get(f'sma_{self.long_period}', sma_long)
        
        # Calculate prediction
        predicted_change = 0.0
        
        # Crossover detection
        if pd.notna(sma_short) and pd.notna(sma_long):
            if pd.notna(prev_sma_short) and pd.notna(prev_sma_long):
                # Golden cross (short crosses above long) = bullish
                if prev_sma_short <= prev_sma_long and sma_short > sma_long:
                    predicted_change = 2.0  # Strong buy signal
                # Death cross (short crosses below long) = bearish
                elif prev_sma_short >= prev_sma_long and sma_short < sma_long:
                    predicted_change = -2.0  # Strong sell signal
                else:
                    # Price vs SMA deviation
                    if pd.notna(sma_short):
                        deviation = (current_price - sma_short) / sma_short * 100
                        predicted_change = deviation * 0.3
        
        return predicted_change


class EMAAnalyzer(BaseAnalyzer):
    """Exponential Moving Average Analyzer"""
    
    def __init__(self, short_period: int = 12, long_period: int = 26):
        self.short_period = short_period
        self.long_period = long_period
    
    @property
    def name(self) -> str:
        return f"EMA_{self.short_period}_{self.long_period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[f'ema_{self.short_period}'] = df['close'].ewm(span=self.short_period, adjust=False).mean()
        df[f'ema_{self.long_period}'] = df['close'].ewm(span=self.long_period, adjust=False).mean()
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on EMA crossover"""
        if len(df) < self.long_period:
            return 0.0
        
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last
        
        ema_short = last.get(f'ema_{self.short_period}', last['close'])
        ema_long = last.get(f'ema_{self.long_period}', last['close'])
        prev_ema_short = prev.get(f'ema_{self.short_period}', ema_short)
        prev_ema_long = prev.get(f'ema_{self.long_period}', ema_long)
        
        predicted_change = 0.0
        
        if pd.notna(ema_short) and pd.notna(ema_long):
            if pd.notna(prev_ema_short) and pd.notna(prev_ema_long):
                # Golden cross
                if prev_ema_short <= prev_ema_long and ema_short > ema_long:
                    predicted_change = 2.5
                # Death cross
                elif prev_ema_short >= prev_ema_long and ema_short < ema_long:
                    predicted_change = -2.5
                else:
                    deviation = (last['close'] - ema_short) / ema_short * 100
                    predicted_change = deviation * 0.3
        
        return predicted_change


class RSIAnalyzer(BaseAnalyzer):
    """Relative Strength Index Analyzer"""
    
    def __init__(self, period: int = 14):
        self.period = period
    
    @property
    def name(self) -> str:
        return f"RSI_{self.period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=self.period).mean()
        avg_loss = loss.rolling(window=self.period).mean()
        
        # Use EWMA for smoother RSI
        avg_gain = gain.ewm(span=self.period, adjust=False).mean()
        avg_loss = loss.ewm(span=self.period, adjust=False).mean()
        
        rs = avg_gain / avg_loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on RSI levels"""
        if len(df) < self.period or 'rsi' not in df.columns:
            return 0.0
        
        last_rsi = df.iloc[-1].get('rsi', 50)
        
        if pd.isna(last_rsi):
            return 0.0
        
        # RSI prediction model
        if last_rsi < 30:
            # Oversold - predict bounce
            predicted_change = (30 - last_rsi) * 0.15
        elif last_rsi > 70:
            # Overbought - predict pullback
            predicted_change = -(last_rsi - 70) * 0.15
        else:
            # Neutral zone - small adjustment based on RSI position
            predicted_change = (50 - last_rsi) * 0.02
        
        return predicted_change


class MACDAnalyzer(BaseAnalyzer):
    """MACD (Moving Average Convergence Divergence) Analyzer"""
    
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal
    
    @property
    def name(self) -> str:
        return f"MACD_{self.fast}_{self.slow}_{self.signal}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        ema_fast = df['close'].ewm(span=self.fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.slow, adjust=False).mean()
        
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=self.signal, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on MACD crossover and histogram"""
        if len(df) < self.slow:
            return 0.0
        
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last
        
        macd = last.get('macd', 0)
        signal = last.get('macd_signal', 0)
        hist = last.get('macd_hist', 0)
        
        prev_macd = prev.get('macd', macd)
        prev_signal = prev.get('macd_signal', signal)
        
        predicted_change = 0.0
        
        if pd.notna(macd) and pd.notna(signal):
            # Crossover detection
            if prev_macd <= prev_signal and macd > signal:
                predicted_change = 2.5  # Bullish crossover
            elif prev_macd >= prev_signal and macd < signal:
                predicted_change = -2.5  # Bearish crossover
            else:
                # Use histogram as momentum indicator
                if pd.notna(hist):
                    predicted_change = np.sign(hist) * min(abs(hist) * 2, 3)
        
        return predicted_change


class StochasticAnalyzer(BaseAnalyzer):
    """Stochastic Oscillator Analyzer"""
    
    def __init__(self, k_period: int = 14, d_period: int = 3):
        self.k_period = k_period
        self.d_period = d_period
    
    @property
    def name(self) -> str:
        return f"STOCH_{self.k_period}_{self.d_period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        low_min = df['low'].rolling(window=self.k_period).min()
        high_max = df['high'].rolling(window=self.k_period).max()
        
        df['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min)
        df['stoch_d'] = df['stoch_k'].rolling(window=self.d_period).mean()
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on Stochastic signals"""
        if len(df) < self.k_period or 'stoch_k' not in df.columns:
            return 0.0
        
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last
        
        k = last.get('stoch_k', 50)
        d = last.get('stoch_d', 50)
        prev_k = prev.get('stoch_k', k)
        prev_d = prev.get('stoch_d', d)
        
        if pd.isna(k) or pd.isna(d):
            return 0.0
        
        predicted_change = 0.0
        
        # Crossover signals
        if prev_k <= prev_d and k > d:
            predicted_change = 2.0  # Bullish
        elif prev_k >= prev_d and k < d:
            predicted_change = -2.0  # Bearish
        else:
            # Overbought/Oversold
            if k < 20:
                predicted_change = (20 - k) * 0.1
            elif k > 80:
                predicted_change = -(k - 80) * 0.1
        
        return predicted_change


class BollingerAnalyzer(BaseAnalyzer):
    """Bollinger Bands Analyzer"""
    
    def __init__(self, period: int = 20, std_dev: float = 2.0):
        self.period = period
        self.std_dev = std_dev
    
    @property
    def name(self) -> str:
        return f"BB_{self.period}_{self.std_dev}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        sma = df['close'].rolling(window=self.period).mean()
        std = df['close'].rolling(window=self.period).std()
        
        df['bb_upper'] = sma + (std * self.std_dev)
        df['bb_middle'] = sma
        df['bb_lower'] = sma - (std * self.std_dev)
        
        # %B indicator
        df['bb_pctb'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on Bollinger Bands position"""
        if len(df) < self.period:
            return 0.0
        
        last = df.iloc[-1]
        
        price = last['close']
        upper = last.get('bb_upper', price)
        lower = last.get('bb_lower', price)
        pctb = last.get('bb_pctb', 0.5)
        
        if pd.isna(upper) or pd.isna(lower) or upper == lower:
            return 0.0
        
        predicted_change = 0.0
        
        # Position-based prediction
        if pctb < 0:
            predicted_change = abs(pctb) * 3  # Near lower band - bounce
        elif pctb > 1:
            predicted_change = -(pctb - 1) * 3  # Near upper band - pullback
        else:
            # Within bands - use position
            predicted_change = (0.5 - pctb) * 1
        
        return predicted_change


class ATRAnalyzer(BaseAnalyzer):
    """Average True Range Analyzer"""
    
    def __init__(self, period: int = 14):
        self.period = period
    
    @property
    def name(self) -> str:
        return f"ATR_{self.period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = true_range.rolling(window=self.period).mean()
        
        # ATR ratio (volatility percentage)
        df['atr_ratio'] = df['atr'] / df['close'] * 100
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """ATR is for volatility, not direction - return neutral"""
        # ATR alone doesn't predict direction, only volatility
        # Return 0 as it requires combination with other indicators
        return 0.0


class PriceMomentumAnalyzer(BaseAnalyzer):
    """Price Momentum based on recent price changes"""
    
    def __init__(self, periods: list = None):
        self.periods = periods or [5, 10, 20]
    
    @property
    def name(self) -> str:
        return f"MOMENTUM_{'_'.join(map(str, self.periods))}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        for p in self.periods:
            df[f'momentum_{p}'] = df['close'].pct_change(periods=p) * 100
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on momentum continuation"""
        if len(df) < max(self.periods):
            return 0.0
        
        predicted_change = 0.0
        weights = [0.5, 0.3, 0.2]  # Recent momentum weighted more
        
        for i, p in enumerate(self.periods):
            mom = df.iloc[-1].get(f'momentum_{p}', 0)
            if pd.notna(mom):
                predicted_change += mom * weights[i]
        
        # Dampen the prediction
        return predicted_change * 0.3


class VolumeAnalyzer(BaseAnalyzer):
    """Volume-based analysis"""
    
    def __init__(self, period: int = 20):
        self.period = period
    
    @property
    def name(self) -> str:
        return f"VOLUME_{self.period}"
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['volume_sma'] = df['volume'].rolling(window=self.period).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df
    
    def predict(self, df: pd.DataFrame) -> float:
        """Predict based on volume patterns"""
        if len(df) < self.period:
            return 0.0
        
        last = df.iloc[-1]
        
        vol_ratio = last.get('volume_ratio', 1)
        price_change = df.iloc[-1]['close'] - df.iloc[-2]['close']
        
        if pd.isna(vol_ratio):
            return 0.0
        
        predicted_change = 0.0
        
        # High volume with price change suggests continuation
        if vol_ratio > 1.5:
            predicted_change = np.sign(price_change) * vol_ratio * 0.5
        
        return predicted_change


# Registry of all analyzers
ANALYZER_REGISTRY = {
    'sma_5_20': lambda: SMAAnalyzer(5, 20),
    'sma_5_50': lambda: SMAAnalyzer(5, 50),
    'sma_20_50': lambda: SMAAnalyzer(20, 50),
    'ema_12_26': lambda: EMAAnalyzer(12, 26),
    'rsi_14': lambda: RSIAnalyzer(14),
    'macd': lambda: MACDAnalyzer(),
    'stochastic': lambda: StochasticAnalyzer(),
    'bollinger': lambda: BollingerAnalyzer(),
    'atr': lambda: ATRAnalyzer(),
    'momentum': lambda: PriceMomentumAnalyzer(),
    'volume': lambda: VolumeAnalyzer(),
}


def get_all_analyzers() -> Dict[str, BaseAnalyzer]:
    """Get all available analyzers"""
    return {name: factory() for name, factory in ANALYZER_REGISTRY.items()}


def run_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Run all analyzers on the dataframe
    
    Returns:
        - DataFrame with all indicator columns added
        - Dict of {analyzer_name: predicted_change%}
    """
    df = df.copy()
    predictions = {}
    
    analyzers = get_all_analyzers()
    
    for name, analyzer in analyzers.items():
        try:
            # Calculate indicators
            df = analyzer.analyze(df)
            
            # Get prediction
            pred = analyzer.predict(df)
            predictions[name] = pred
            
        except Exception as e:
            print(f"[WARN] Analyzer {name} failed: {e}")
            predictions[name] = 0.0
    
    return df, predictions


if __name__ == "__main__":
    # Quick test with sample data
    import pandas as pd
    
    # Create sample data
    dates = pd.date_range('2024-01-01', periods=250)
    np.random.seed(42)
    
    data = {
        'date': dates,
        'open': 50000 + np.cumsum(np.random.randn(250) * 500),
        'high': 51000 + np.cumsum(np.random.randn(250) * 500),
        'low': 49000 + np.cumsum(np.random.randn(250) * 500),
        'close': 50000 + np.cumsum(np.random.randn(250) * 500),
        'volume': np.random.randint(1000000, 10000000, 250)
    }
    
    df = pd.DataFrame(data)
    df, predictions = run_analysis(df)
    
    print("Predictions:")
    for name, pred in predictions.items():
        print(f"  {name}: {pred:.2f}%")
