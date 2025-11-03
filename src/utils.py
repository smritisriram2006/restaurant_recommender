# src/utils.py

import pandas as pd
import joblib
import os

def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the restaurant dataset from a specified CSV file path.

    Args:
        path (str): The file path to the CSV dataset.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the dataset, or an empty
                      DataFrame if loading fails.
    """
    try:
        df = pd.read_csv(path)
        print(f"✅ Dataset loaded successfully from '{path}'. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ ERROR: The file was not found at '{path}'. Please check the path in main.py.")
        return pd.DataFrame()
    except Exception as e:
        print(f"❌ An unexpected error occurred while loading the dataset: {e}")
        return pd.DataFrame()

def print_recommendations(df: pd.DataFrame):
    """
    Print the recommended restaurants in a clean, formatted, and user-friendly way.

    Args:
        df (pd.DataFrame): A DataFrame containing the restaurant recommendations.
    """
    if df.empty:
        print("\nCould not find any restaurants matching your criteria. Please try again with different preferences.")
        return

    print("\n" + "="*60)
    print("🌟 Here are your Top Restaurant Recommendations 🌟")
    print("="*60)
    
    for i, row in df.iterrows():
        print(f"\n{i+1}. {row['Restaurant Name']}")
        print(f"   📍 Location: {row['Locality']}, {row['City']}")
        print(f"   🍽️ Cuisines: {row['Cuisines']}")
        print(f"   💰 Cost for Two: {row['Average Cost for two']} | Price Range: {'💲'*row['Price range']}")
        print(f"   ⭐ Rating: {row['Aggregate rating']} ({row['Votes']} votes)")
    print("\n" + "="*60)

def get_user_preferences(cities: list, cuisines: list) -> dict:
    """
    Interactively prompt the user to get their restaurant preferences,
    using a numbered list for city selection to simulate a dropdown menu.

    Args:
        cities (list): A sorted list of available cities to guide the user.
        cuisines (list): A list of available cuisines to guide the user.

    Returns:
        dict: A dictionary containing the user's preferences.
    """
    print("\n" + "="*50)
    print("🤖 Tell us your preferences!")
    print("="*50)
    
    # --- Get Cuisines (Text Input) ---
    print(f"\nAvailable cuisines include: {', '.join(cuisines[:5])}, etc.")
    user_cuisines_str = input("Enter your desired cuisines, separated by commas (e.g., North Indian, Chinese): ")
    user_cuisines = [c.strip() for c in user_cuisines_str.split(',')]

    # --- Get City (Simulated Dropdown) ---
    print("\n--- Select a City by number ---")
    for i, city in enumerate(cities, start=1):
        print(f"{i}. {city}")
    
    user_city = ""
    while True:
        try:
            choice = int(input(f"\nEnter the number for your desired city (1-{len(cities)}): "))
            if 1 <= choice <= len(cities):
                # We subtract 1 because lists are 0-indexed
                user_city = cities[choice - 1]
                print(f"✅ You selected: {user_city}")
                break
            else:
                print(f"Invalid number. Please enter a number between 1 and {len(cities)}.")
        except ValueError:
            print("Invalid input. Please enter a number.")
            
    # --- Get Price Range (with validation) ---
    while True:
        try:
            user_price = int(input("\nEnter your desired price range (1=cheap, 4=expensive): "))
            if 1 <= user_price <= 4:
                break
            else:
                print("Invalid input. Please enter a number between 1 and 4.")
        except ValueError:
            print("Invalid input. Please enter a number.")
            
    # --- Get Minimum Rating (with validation) ---
    while True:
        try:
            user_rating = float(input("Enter the minimum acceptable rating (0.0 to 5.0): "))
            if 0.0 <= user_rating <= 5.0:
                break
            else:
                print("Invalid input. Please enter a number between 0.0 and 5.0.")
        except ValueError:
            print("Invalid input. Please enter a number.")

    # --- Get Binary Preferences ---
    user_booking_str = input("Do you need table booking? (y/n): ").lower()
    user_booking = 'Yes' if user_booking_str == 'y' else 'No'
    
    user_delivery_str = input("Do you need online delivery? (y/n): ").lower()
    user_delivery = 'Yes' if user_delivery_str == 'y' else 'No'

    print("="*50)

    return {
        "Cuisines": user_cuisines,
        "City": user_city,
        "Price range": user_price,
        "Min Rating": user_rating,
        "Has Table booking": user_booking,
        "Has Online delivery": user_delivery,
    }

def save_artifacts(artifacts: dict, directory: str = "models"):
    """Saves pre-trained artifacts (scaler, columns) to disk for later use."""
    os.makedirs(directory, exist_ok=True)
    for name, obj in artifacts.items():
        path = os.path.join(directory, f"{name}.pkl")
        joblib.dump(obj, path)
        print(f"✅ Artifact '{name}' saved to '{path}'")

def load_artifacts(names: list, directory: str = "models") -> dict:
    """Loads pre-trained artifacts from disk."""
    artifacts = {}
    for name in names:
        path = os.path.join(directory, f"{name}.pkl")
        try:
            artifacts[name] = joblib.load(path)
            print(f"✅ Artifact '{name}' loaded from '{path}'")
        except FileNotFoundError:
            print(f"❌ Artifact '{name}' not found at '{path}'. Please ensure preprocessing was run.")
            return None
    return artifacts