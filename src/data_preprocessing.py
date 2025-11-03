# src/data_preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    """
    Preprocess the restaurant dataset for content-based recommendation.
    This function selects key features, handles missing values, encodes categorical
    data, and scales numeric data to create a comprehensive feature matrix.
    
    Args:
        df (pd.DataFrame): Raw restaurant dataset.
    
    Returns:
        X (pd.DataFrame): The fully preprocessed feature matrix for all restaurants.
        scaler (StandardScaler): The fitted scaler for numeric features.
        cuisine_columns (list): A list of all one-hot encoded cuisine column names.
        city_columns (list): A list of all one-hot encoded city column names.
        original_data (pd.DataFrame): The cleaned DataFrame with original names, ratings, etc.,
                                      for displaying recommendations.
    """
    
    # --- 1. Drop Irrelevant and Data-Leakage Columns ---
    cols_to_drop = [
        'Restaurant ID', 'Address', 'Locality Verbose', 'Rating color', 
        'Rating text', 'Switch to order menu', 'Currency', 'Country Code'
    ]
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

    # --- 2. Handle Missing Values ---
    df['Cuisines'] = df['Cuisines'].fillna('Unknown')
    for col in ['Has Table booking', 'Has Online delivery']:
        df[col] = df[col].fillna('No')
    
    numeric_cols = ['Price range', 'Aggregate rating', 'Votes', 'Average Cost for two', 'Longitude', 'Latitude']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # --- 3. Encode Binary Features (Yes/No to 1/0) ---
    df['Has Table booking'] = df['Has Table booking'].map({'Yes': 1, 'No': 0})
    df['Has Online delivery'] = df['Has Online delivery'].map({'Yes': 1, 'No': 0})

    original_data = df.copy()

    # --- 4. Encode Categorical Features (One-Hot Encoding) ---
    cuisine_dummies = df['Cuisines'].str.get_dummies(sep=', ')
    
    # --- FIX: Convert cuisine columns to lowercase for case-insensitive matching ---
    cuisine_dummies.columns = cuisine_dummies.columns.str.lower().str.strip()
    cuisine_columns = cuisine_dummies.columns.tolist()
    
    city_dummies = pd.get_dummies(df['City'], prefix='City', drop_first=False)
    city_columns = city_dummies.columns.tolist()

    # --- 5. Assemble the Feature Matrix ---
    features = df[['Longitude', 'Latitude', 'Average Cost for two', 'Price range', 'Votes', 
                   'Has Table booking', 'Has Online delivery', 'Aggregate rating']]
                   
    X = pd.concat([features, cuisine_dummies, city_dummies], axis=1)
    
    # --- 6. Scale Numeric Features ---
    scaler = StandardScaler()
    cols_to_scale = ['Longitude', 'Latitude', 'Average Cost for two', 'Price range', 'Votes', 'Aggregate rating']
    X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])
    
    print(f"✅ Data preprocessed successfully. Feature matrix shape: {X.shape}")
    
    return X, scaler, cuisine_columns, city_columns, original_data