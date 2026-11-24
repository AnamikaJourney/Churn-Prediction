import os
import json
import requests


def generate_retention_advice(
    customer_data,
    prediction,
    probability,
    risk_category,
    important_factors
):

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return None, "OpenRouter API key not configured."

    prompt = f"""
Analyze this telecom customer and provide personalized retention advice.

Customer data:
{customer_data}

Prediction: {prediction}
Churn probability: {probability}%
Risk category: {risk_category}

Important factors:
{important_factors}

Return a JSON object with exactly these keys:

analysis: 2-3 concise sentences explaining the customer situation.
concerns: array containing exactly 3 short concerns.
strategies: array containing exactly 3 practical retention actions.
customer_message: short friendly message for the customer.

Be specific to the supplied data.
Do not invent facts.
Do not claim correlation proves causation.
Keep responses concise.
"""

    try:

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",

            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },

            json={
                "model": "baidu/ernie-5.5-flash-preview:free",

                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a telecom retention advisor. "
                            "Return valid JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],

                "response_format": {
                    "type": "json_object"
                },

                "max_tokens": 700,
                "temperature": 0.3,
            },

            timeout=60,
        )

        response.raise_for_status()

        result = response.json()

        advice_text = result["choices"][0]["message"]["content"]

        advice = json.loads(advice_text)

        # Validate expected structure
        required_keys = [
            "analysis",
            "concerns",
            "strategies",
            "customer_message",
        ]

        for key in required_keys:
            if key not in advice:
                raise ValueError(f"AI response missing field: {key}")

        if not isinstance(advice["concerns"], list):
            raise ValueError("Concerns must be a list.")

        if not isinstance(advice["strategies"], list):
            raise ValueError("Strategies must be a list.")

        return advice, None

    except Exception as e:

        print("AI RETENTION ADVISOR ERROR:", str(e))

        return None, str(e)