from predictor.ml_model import model


def get_model_explainability():

    preprocessing = model.named_steps["preprocessing"]
    encoding = model.named_steps["encoding"]
    classifier = model.named_steps["model"]

    ordinal_encoder = preprocessing.named_transformers_["cat"]
    categorical_features = preprocessing.transformers_[1][2]

    category_mapping = {}

    for feature, categories in zip(
        categorical_features,
        ordinal_encoder.categories_
    ):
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

            readable_name = f"{original_feature}: {category}"

        results.append({
            "feature": readable_name,
            "coefficient": float(coefficient),
            "impact": "Positive" if coefficient > 0 else "Negative",
            "magnitude": abs(float(coefficient))
        })

    results.sort(
        key=lambda x: x["magnitude"],
        reverse=True
    )
    max_magnitude = max(
      feature["magnitude"] for feature in results
)

    for feature in results:
      feature["percentage"] = (
        feature["magnitude"] / max_magnitude * 100
    )
    return results