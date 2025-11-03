# frontend/app.py

import streamlit as st
import pandas as pd
import os
import sys
import folium
from streamlit_folium import st_folium

# --- 1. PATH SETUP ---
# This ensures the app can find the 'src' directory for our project modules
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.data_preprocessing import preprocess_data
from src.recommendation import recommend_restaurants
from src.utils import load_dataset

# --- 2. STREAMLIT PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Restaurant Recommender",
    page_icon="🍽️",
    layout="wide",
)

# --- 3. DATA LOADING AND CACHING ---
@st.cache_data
def load_and_preprocess_data(path):
    """
    Loads and preprocesses the data. The @st.cache_data decorator ensures
    this heavy operation runs only once, making the app much faster.
    """
    df = load_dataset(path)
    if df is not None and not df.empty:
        return preprocess_data(df)
    return None

# --- 4. MAIN APPLICATION LOGIC ---
st.title("🍽️ Restaurant Recommendation System")
st.markdown("Find the perfect restaurant using a content-based recommender built with Scikit-learn.")

# Construct a robust, absolute path to the data file
data_path = os.path.join(PROJECT_ROOT, "data", "Dataset .csv")
processed_artifacts = load_and_preprocess_data(data_path)

if processed_artifacts is None:
    st.error(f"Dataset not found or failed to process. Please ensure the file exists at: '{data_path}'")
else:
    X, scaler, cuisine_columns, city_columns, original_data = processed_artifacts

    # Initialize session state to store recommendations and prevent them from disappearing
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = None

    # Create the tabbed interface for a clean layout
    tab1, tab2, tab3 = st.tabs(["**Recommend Restaurants**", "**Explore the Data**", "**How It Works**"])

    # ============================ TAB 1: RECOMMENDER ============================
    with tab1:
        # --- Sidebar for User Preferences ---
        with st.sidebar:
            st.header("🤖 Your Preferences")
            
            available_cuisines = sorted([c.title() for c in cuisine_columns])
            available_cities = sorted(original_data['City'].unique())
            
            # Set a default city robustly
            default_city_index = available_cities.index("New Delhi") if "New Delhi" in available_cities else 0

            selected_cuisines = st.multiselect("Select desired cuisines:", available_cuisines, default=["North Indian", "Chinese"])
            selected_city = st.selectbox("Select a city:", available_cities, index=default_city_index)
            selected_price = st.slider("Price Range (1=Cheap, 4=Expensive):", 1, 4, 2)
            selected_rating = st.slider("Minimum Acceptable Rating:", 0.0, 5.0, 4.0, 0.1)
            has_booking = st.toggle("Table Booking Available?", value=True)
            has_delivery = st.toggle("Online Delivery Available?", value=True)

            if st.button("Get Recommendations", type="primary", use_container_width=True):
                with st.spinner("Finding the best restaurants for you..."):
                    user_pref = {
                        "Cuisines": [c.lower() for c in selected_cuisines],
                        "City": selected_city,
                        "Price range": selected_price,
                        "Min Rating": selected_rating,
                        "Has Table booking": 'Yes' if has_booking else 'No',
                        "Has Online delivery": 'Yes' if has_delivery else 'No',
                    }
                    
                    recommendations_df = recommend_restaurants(
                        user_pref=user_pref, X=X, original_data=original_data, scaler=scaler,
                        cuisine_columns=cuisine_columns, city_columns=city_columns, top_n=5
                    )
                    st.session_state.recommendations = recommendations_df

        # --- Display Recommendations ---
        st.header("🌟 Your Top Recommendations")

        if st.session_state.recommendations is not None:
            recs = st.session_state.recommendations
            if recs.empty:
                st.warning("No restaurants found matching your criteria. Try relaxing your filters!")
            else:
                # --- Folium Interactive Map with Custom Icons ---
                st.subheader("Map of Recommended Restaurants")
                
                avg_lat = recs['Latitude'].mean()
                avg_lon = recs['Longitude'].mean()
                m = folium.Map(location=[avg_lat, avg_lon], zoom_start=12)

                # --- NEW: Define a custom icon before the loop ---
                # We use the Font Awesome ('fa') library for the 'utensils' icon
                custom_icon = folium.Icon(
                    color="red",
                    icon_color="white",
                    icon="utensils", # Represents a knife and fork
                    prefix="fa" # Font Awesome
                )

                # Add a marker for each recommended restaurant using the custom icon
                for _, row in recs.iterrows():
                    folium.Marker(
                        [row['Latitude'], row['Longitude']],
                        tooltip=row['Restaurant Name'],
                        popup=f"<b>{row['Restaurant Name']}</b><br>Rating: {row['Aggregate rating']} ⭐",
                        icon=custom_icon # --- NEW: Apply the custom icon here ---
                    ).add_to(m)

                # Render the Folium map in Streamlit
                st_folium(m, width=725, height=500, returned_objects=[])


                st.subheader("Details")
                for i, row in recs.iterrows():
                    st.markdown(f"### {i+1}. {row['Restaurant Name']}")
                    st.markdown(
                        f"**📍 Location:** {row['Locality']}, {row['City']} | "
                        f"**🍽️ Cuisines:** {row['Cuisines']} | "
                        f"**💰 Price:** {'💲'*row['Price range']} (Avg for two: {row['Average Cost for two']}) | "
                        f"**⭐ Rating: {row['Aggregate rating']}** ({row['Votes']} votes)"
                    )
                    st.markdown("---")
        else:
            st.info("Adjust your preferences in the sidebar and click 'Get Recommendations' to begin!")

    # ============================ TAB 2: DATA EXPLORER ============================
    with tab2:
        st.header("📊 Explore the Restaurant Dataset")
        st.markdown("Here is a sample of the cleaned dataset used for the recommendations.")
        st.dataframe(original_data.head(10))

        st.subheader("Distribution of Restaurants by City (Top 15)")
        city_counts = original_data['City'].value_counts().nlargest(15)
        st.bar_chart(city_counts)
        
        st.subheader("Distribution of Restaurants by Price Range")
        price_range_counts = original_data['Price range'].value_counts().sort_index()
        st.bar_chart(price_range_counts)

    # ============================ TAB 3: HOW IT WORKS ============================
    with tab3:
        st.header("🧠 How the Recommender Works")
        st.markdown("""
        This recommendation system uses a machine learning technique called **Content-Based Filtering**. Here's a simplified breakdown:
        1.  **Feature Engineering**: Each restaurant is converted into a detailed numerical profile, or "vector".
        2.  **User Profile Creation**: Your preferences are converted into a temporary "ideal user vector".
        3.  **Similarity Calculation (Cosine Similarity)**: The model finds restaurants most similar to your ideal profile using Cosine Similarity.
        """)
        st.latex(r'''
        \text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}
        ''')
        st.markdown("4.  **Ranking and Output**: Restaurants are ranked by their similarity score, and the top 5 are presented to you.")