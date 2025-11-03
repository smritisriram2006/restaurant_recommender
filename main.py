# main.py

import os
from src.utils import load_dataset, get_user_preferences, print_recommendations
from src.data_preprocessing import preprocess_data
from src.recommendation import recommend_restaurants

# --- Configuration ---
# Dynamically construct the path to the dataset.
# This makes the script portable and works on any computer, regardless of the project's location.
try:
    # Get the directory of the current script (project's root folder)
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    # Join it with the relative path to the data file
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "Dataset .csv")
except NameError:
    # A fallback for some interactive environments where __file__ is not defined
    DATA_PATH = os.path.join("data", "Dataset .csv")


def main():
    """
    The main function to run the restaurant recommendation pipeline.
    """
    # --- 1. Load Data ---
    # Load the raw dataset from the dynamically constructed path.
    df = load_dataset(DATA_PATH)
    
    # If the dataset fails to load, the returned DataFrame will be empty.
    # We should stop execution if that happens.
    if df.empty:
        print("Halting execution due to data loading failure.")
        return

    # --- 2. Preprocess Data ---
    # This single function call handles cleaning, encoding, and scaling.
    # It returns everything we need for the recommendation step.
    print("\nPreprocessing data... please wait.")
    X, scaler, cuisine_columns, city_columns, original_data = preprocess_data(df)

    # --- 3. Get User Preferences ---
    # To provide helpful prompts, we'll get a list of available cities and cuisines.
    available_cities = sorted(original_data['City'].unique())
    
    # Create a flat, unique, sorted list of all individual cuisines
    all_cuisines_set = set(c.strip() for sublist in original_data['Cuisines'].str.split(',') for c in sublist)
    available_cuisines = sorted(list(all_cuisines_set))

    # This function interactively asks the user for their input.
    user_pref = get_user_preferences(cities=available_cities, cuisines=available_cuisines)

    # --- 4. Generate Recommendations ---
    # Pass all the necessary components to the recommendation engine.
    print("\nGenerating recommendations based on your preferences...")
    recommendations = recommend_restaurants(
        user_pref=user_pref,
        X=X,
        original_data=original_data,
        scaler=scaler,
        cuisine_columns=cuisine_columns,
        city_columns=city_columns,
        top_n=5  # You can change the number of recommendations here
    )

    # --- 5. Display Results ---
    # Use our utility function to print the final list in a user-friendly format.
    print_recommendations(recommendations)


if __name__ == "__main__":
    # This block ensures that the main() function is called only when
    # the script is executed directly (not when imported as a module).
    main()