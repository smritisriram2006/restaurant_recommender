# src/recommendation.py

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# NOTE: Make sure you have the corrected version of this function from our previous discussions,
# which uses the user's city and rating to create the user vector.

def recommend_restaurants(user_pref, X, original_data, scaler, cuisine_columns, city_columns, top_n=10):
    """
    Recommend restaurants using content-based filtering on a rich feature set.
    """
    
    # --- 1. Create a User Feature Vector ---
    user_vector = pd.DataFrame(0.0, index=[0], columns=X.columns)

    # Encode Cuisines
    for cuisine in user_pref.get("Cuisines", []):
        col_name = cuisine.strip().lower() 
        if col_name in cuisine_columns:
            user_vector.at[0, col_name] = 1.0

    # Encode City
    city = user_pref.get("City", "")
    city_col_name = f"City_{city}"
    if city_col_name in city_columns:
        user_vector.at[0, city_col_name] = 1.0

    # Encode Binary Features
    if user_pref.get("Has Table booking") == 'Yes':
        user_vector.at[0, 'Has Table booking'] = 1.0
    if user_pref.get("Has Online delivery") == 'Yes':
        user_vector.at[0, 'Has Online delivery'] = 1.0
        
    # --- 2. Scale Numeric Features for the User Vector ---
    cols_to_scale = ['Longitude', 'Latitude', 'Average Cost for two', 'Price range', 'Votes', 'Aggregate rating']
    
    city_data = original_data[original_data['City'] == user_pref.get("City")]
    
    mean_longitude = city_data['Longitude'].mean() if not city_data.empty else X['Longitude'].median()
    mean_latitude = city_data['Latitude'].mean() if not city_data.empty else X['Latitude'].median()

    user_numeric_df_unordered = pd.DataFrame({
        'Price range': [user_pref.get("Price range", X['Price range'].median())],
        'Longitude': [mean_longitude],
        'Latitude': [mean_latitude],
        'Average Cost for two': [original_data[original_data['Price range'] == user_pref.get("Price range")]['Average Cost for two'].mean()],
        'Votes': [X['Votes'].median()],
        'Aggregate rating': [user_pref.get("Min Rating", X['Aggregate rating'].median())]
    })
    
    user_numeric_df = user_numeric_df_unordered[cols_to_scale]
    scaled_user_numeric = scaler.transform(user_numeric_df)
    
    for i, col in enumerate(user_numeric_df.columns):
        user_vector.at[0, col] = scaled_user_numeric[0, i]

    # --- 3. Compute Cosine Similarity ---
    similarities = cosine_similarity(user_vector, X)[0]
    
    # --- 4. Filter, Rank, and Select Top N ---
    recommendation_pool = original_data.copy()
    recommendation_pool['similarity'] = similarities
    
    min_rating = user_pref.get("Min Rating", 0)
    recommendation_pool = recommendation_pool[recommendation_pool['City'] == user_pref.get("City")]
    recommendation_pool = recommendation_pool[recommendation_pool['Aggregate rating'] >= min_rating]
    
    recommendation_pool = recommendation_pool.sort_values(
        by=['similarity', 'Aggregate rating', 'Votes'],
        ascending=[False, False, False]
    )
    recommendations = recommendation_pool.head(top_n)
    
    # --- 5. Format and Return ---
    # --- FIX: Add 'Latitude' and 'Longitude' to the list of columns to be returned ---
    display_cols = [
        "Restaurant Name", "City", "Locality", "Cuisines", 
        "Average Cost for two", "Price range", "Aggregate rating", "Votes",
        "Latitude", "Longitude"  # <-- These were missing
    ]
    
    # Ensure all display columns exist in the recommendations DataFrame before selecting
    final_cols = [col for col in display_cols if col in recommendations.columns]
    
    return recommendations[final_cols].reset_index(drop=True)