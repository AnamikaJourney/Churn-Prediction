import pandas as pd
from predictor.ml_model import model

preprocessing = model.named_steps["preprocessing"]
encoding = model.named_steps["encoding"]
classifier = model.named_steps["model"]

ordinal_encoder = preprocessing.named_transformers_["cat"]
categorical_features = preprocessing.transformers_[1][2]

category_mapping = {}

for feature, categories in zip(categorical_features, ordinal_encoder.categories_):
    category_mapping[feature] = {
        str(float(i)): str(category)
        for i, category in enumerate(categories)
    }

feature_names = encoding.get_feature_names_out()
coefficients = classifier.coef_[0]

results = []

for feature, coefficient in zip(feature_names, coefficients):

    if feature.startswith("num__"):
        readable_name = feature.replace("num__", "")

    else:
        encoded_name = feature.replace("cat__", "")
        original_feature, encoded_value = encoded_name.rsplit("_", 1)

        category = category_mapping[original_feature].get(
            encoded_value,
            encoded_value
        )

        readable_name = f"{original_feature} — {category}"

    results.append({
        "Feature": readable_name,
        "Coefficient": round(float(coefficient), 4),
        "Direction": (
            "Increases churn tendency"
            if coefficient > 0
            else "Decreases churn tendency"
        )
    })

importance_df = pd.DataFrame(results)

importance_df = importance_df.sort_values(
    "Coefficient",
    ascending=False
)

print("\nFEATURE COEFFICIENTS\n")
print(importance_df.to_string(index=False))

importance_df.to_csv("feature_coefficients.csv", index=False)

print("\nSaved to feature_coefficients.csv")