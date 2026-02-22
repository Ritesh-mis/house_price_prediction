"""
Generate synthetic house price dataset
"""
import pandas as pd
import numpy as np

np.random.seed(42)

def generate_house_dataset(n=1200):
    locations = ['Downtown', 'Suburbs', 'Rural', 'Waterfront', 'City Center', 'Uptown']
    property_types = ['Apartment', 'Villa', 'Townhouse', 'Condo', 'Bungalow']
    conditions = ['Excellent', 'Good', 'Fair', 'Poor']
    garage = ['Yes', 'No']
    furnishing = ['Furnished', 'Semi-Furnished', 'Unfurnished']

    location_multiplier = {
        'Downtown': 1.4, 'Suburbs': 1.0, 'Rural': 0.7,
        'Waterfront': 1.8, 'City Center': 1.6, 'Uptown': 1.3
    }
    type_multiplier = {
        'Apartment': 0.9, 'Villa': 1.5, 'Townhouse': 1.1,
        'Condo': 1.0, 'Bungalow': 0.95
    }
    condition_multiplier = {
        'Excellent': 1.2, 'Good': 1.0, 'Fair': 0.85, 'Poor': 0.7
    }

    loc = np.random.choice(locations, n)
    ptype = np.random.choice(property_types, n)
    cond = np.random.choice(conditions, n, p=[0.25, 0.45, 0.20, 0.10])
    gar = np.random.choice(garage, n, p=[0.6, 0.4])
    furn = np.random.choice(furnishing, n)

    area = np.random.randint(500, 5000, n)
    bedrooms = np.random.randint(1, 7, n)
    bathrooms = np.clip(bedrooms - np.random.randint(0, 2, n), 1, 6)
    floors = np.random.randint(1, 4, n)
    year_built = np.random.randint(1970, 2023, n)
    property_age = 2024 - year_built
    distance_to_center = np.round(np.random.uniform(0.5, 30.0, n), 1)
    nearby_schools = np.random.randint(0, 6, n)
    nearby_hospitals = np.random.randint(0, 4, n)
    crime_rate = np.round(np.random.uniform(1.0, 10.0, n), 1)
    green_area_nearby = np.random.choice([0, 1], n, p=[0.4, 0.6])

    # Price calculation
    base_price = (
        area * 150 +
        bedrooms * 15000 +
        bathrooms * 8000 +
        (gar == 'Yes').astype(int) * 12000 +
        floors * 5000 -
        property_age * 500 -
        distance_to_center * 2000 +
        nearby_schools * 3000 -
        crime_rate * 4000 +
        green_area_nearby * 8000
    )

    loc_mult = np.array([location_multiplier[l] for l in loc])
    type_mult = np.array([type_multiplier[t] for t in ptype])
    cond_mult = np.array([condition_multiplier[c] for c in cond])

    noise = np.random.normal(1.0, 0.05, n)
    price = base_price * loc_mult * type_mult * cond_mult * noise
    price = np.clip(price, 50000, 5000000).astype(int)

    df = pd.DataFrame({
        'house_id': range(1, n+1),
        'area_sqft': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'floors': floors,
        'year_built': year_built,
        'property_age': property_age,
        'location': loc,
        'property_type': ptype,
        'condition': cond,
        'garage': gar,
        'furnishing_status': furn,
        'distance_to_center_km': distance_to_center,
        'nearby_schools': nearby_schools,
        'nearby_hospitals': nearby_hospitals,
        'crime_rate': crime_rate,
        'green_area_nearby': green_area_nearby,
        'price': price
    })

    # Introduce missing values
    for col in ['area_sqft', 'property_age', 'crime_rate', 'distance_to_center_km']:
        df.loc[df.sample(frac=0.03, random_state=42).index, col] = np.nan

    return df


if __name__ == '__main__':
    df = generate_house_dataset(1200)
    df.to_csv('house_prices.csv', index=False)
    print(f"✅ Dataset created: {df.shape}")
    print(f"   Price range: ${df['price'].min():,} – ${df['price'].max():,}")
    print(f"   Avg price  : ${df['price'].mean():,.0f}")
    print(df.head())
