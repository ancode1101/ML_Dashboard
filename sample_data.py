"""
Sample data generator for testing the ML Dashboard
Creates sample datasets with different characteristics
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
import os

def create_sample_classification_data():
    """Create a sample classification dataset"""
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=3,
        random_state=42
    )
    
    # Create feature names
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Add some missing values randomly
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'feature_3'] = np.nan
    
    # Add some categorical features
    df['category'] = np.random.choice(['A', 'B', 'C'], size=len(df))
    df['region'] = np.random.choice(['North', 'South', 'East', 'West'], size=len(df))
    
    return df

def create_sample_regression_data():
    """Create a sample regression dataset"""
    X, y = make_regression(
        n_samples=500,
        n_features=8,
        noise=0.1,
        random_state=42
    )
    
    # Create feature names
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

def create_sample_mixed_data():
    """Create a sample dataset with mixed data types"""
    np.random.seed(42)
    n_samples = 800
    
    data = {
        'age': np.random.normal(35, 10, n_samples),
        'income': np.random.lognormal(10, 0.5, n_samples),
        'education_years': np.random.poisson(12, n_samples),
        'experience': np.random.exponential(5, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'department': np.random.choice(['IT', 'Finance', 'Marketing', 'HR'], n_samples),
        'performance_score': np.random.uniform(0, 100, n_samples),
        'satisfaction': np.random.choice([1, 2, 3, 4, 5], n_samples),
        'target': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=30, replace=False)
    df.loc[missing_indices, 'income'] = np.nan
    
    return df

def create_sample_time_series_data():
    """Create a sample time series dataset"""
    np.random.seed(42)
    n_samples = 365
    
    # Create date range
    dates = pd.date_range('2023-01-01', periods=n_samples, freq='D')
    
    # Generate time series data with trend and seasonality
    trend = np.linspace(100, 150, n_samples)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n_samples) / 365.25)
    noise = np.random.normal(0, 5, n_samples)
    
    data = {
        'date': dates,
        'value': trend + seasonal + noise,
        'category': np.random.choice(['A', 'B', 'C'], n_samples),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
        'target': np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.3, 0.3])
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=20, replace=False)
    df.loc[missing_indices, 'value'] = np.nan
    
    return df

def create_sample_hierarchical_data():
    """Create a sample hierarchical dataset"""
    np.random.seed(42)
    n_samples = 1000
    
    # Create hierarchical structure
    countries = ['USA', 'Canada', 'Mexico', 'Brazil', 'Argentina']
    states = {
        'USA': ['California', 'Texas', 'New York', 'Florida'],
        'Canada': ['Ontario', 'Quebec', 'British Columbia'],
        'Mexico': ['Mexico City', 'Guadalajara', 'Monterrey'],
        'Brazil': ['São Paulo', 'Rio de Janeiro', 'Brasília'],
        'Argentina': ['Buenos Aires', 'Córdoba', 'Rosario']
    }
    
    data = []
    for country in countries:
        for state in states[country]:
            n_state = np.random.randint(50, 200)
            for _ in range(n_state):
                data.append({
                    'country': country,
                    'state': state,
                    'sales': np.random.lognormal(8, 1),
                    'profit': np.random.lognormal(6, 0.8),
                    'customers': np.random.poisson(100),
                    'target': np.random.choice([0, 1], p=[0.7, 0.3])
                })
    
    df = pd.DataFrame(data)
    
    # Add some missing values
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices, 'sales'] = np.nan
    
    return df

def save_sample_datasets():
    """Save sample datasets to CSV files"""
    # Create output directory
    os.makedirs('sample_datasets', exist_ok=True)
    
    # Generate and save datasets
    datasets = {
        'classification_sample.csv': create_sample_classification_data(),
        'regression_sample.csv': create_sample_regression_data(),
        'mixed_data_sample.csv': create_sample_mixed_data(),
        'time_series_sample.csv': create_sample_time_series_data(),
        'hierarchical_sample.csv': create_sample_hierarchical_data()
    }
    
    for filename, df in datasets.items():
        filepath = os.path.join('sample_datasets', filename)
        df.to_csv(filepath, index=False)
        print(f"✅ Created {filepath} with shape {df.shape}")

if __name__ == "__main__":
    print("🚀 Generating sample datasets...")
    save_sample_datasets()
    print("✅ Sample datasets created successfully!")
    print("\n📁 Available sample datasets:")
    print("   - classification_sample.csv: Multi-class classification data")
    print("   - regression_sample.csv: Regression data with continuous target")
    print("   - mixed_data_sample.csv: Mixed data types with categorical features")
    print("   - time_series_sample.csv: Time series data with dates and trends")
    print("   - hierarchical_sample.csv: Hierarchical data for sunburst charts")
