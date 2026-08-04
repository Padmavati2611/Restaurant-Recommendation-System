import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load dataset
df = pd.read_csv("Dataset .csv")


# Handle missing values
df["Cuisines"] = df["Cuisines"].fillna("Unknown")


# Encode categorical columns
encoder = LabelEncoder()

df["City"] = encoder.fit_transform(df["City"])
df["Currency"] = encoder.fit_transform(df["Currency"])
df["Rating color"] = encoder.fit_transform(df["Rating color"])
df["Rating text"] = encoder.fit_transform(df["Rating text"])


# Create combined feature
df["features"] = (
    df["Cuisines"].astype(str)
    + " "
    + df["Price range"].astype(str)
)


# Convert text into vectors
cv = CountVectorizer()

feature_matrix = cv.fit_transform(df["features"])


# Similarity calculation
similarity = cosine_similarity(feature_matrix)



def recommend_restaurant(cuisine, price):

    user_input = cuisine + " " + str(price)

    user_vector = cv.transform([user_input])

    scores = cosine_similarity(
        user_vector,
        feature_matrix
    )

    scores = scores.flatten()

    top_indices = scores.argsort()[::-1][:5]


    recommendations = df.iloc[top_indices][
        [
            "Restaurant Name",
            "Cuisines",
            "Price range",
            "Aggregate rating",
            "Average Cost for two"
        ]
    ]

    return recommendations



# User input

cuisine = input("Enter Cuisine: ")

price = int(input("Enter Price Range (1-4): "))


# Store recommendation result

result = recommend_restaurant(
    cuisine,
    price
)


print("\nTop 5 Recommended Restaurants:\n")

print(result)



# -------------------------------
# Recommendation Graph
# -------------------------------

plt.figure(figsize=(10,5))


plt.bar(
    result["Restaurant Name"],
    result["Aggregate rating"]
)


plt.xticks(rotation=45, ha="right")

plt.xlabel("Restaurant Name")

plt.ylabel("Aggregate Rating")

plt.title(
    "Top Recommended Restaurants Rating"
)


plt.tight_layout()


plt.savefig(
    "recommendation_graph.png"
)


plt.show()