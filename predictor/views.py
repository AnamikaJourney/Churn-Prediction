import pandas as pd

from django.shortcuts import render
from .ml_model import model, threshold
from predictor.explainability import get_model_explainability
import json
from .ai_service import generate_retention_advice
def home(request):
    return render(request, 'predictor/home.html')


# def predict(request):

    if request.method == 'GET':
        return render(request, 'predictor/predict.html')

    if request.method == 'POST':

        try:
            # Collect customer input
            data = {
                'gender': request.POST.get('gender'),
               'SeniorCitizen': request.POST.get('SeniorCitizen'),
                'Partner': request.POST.get('Partner'),
                'Dependents': request.POST.get('Dependents'),
                'tenure': int(request.POST.get('tenure')),
                'PhoneService': request.POST.get('PhoneService'),
                'MultipleLines': request.POST.get('MultipleLines'),
                'InternetService': request.POST.get('InternetService'),
                'OnlineSecurity': request.POST.get('OnlineSecurity'),
                'OnlineBackup': request.POST.get('OnlineBackup'),
                'DeviceProtection': request.POST.get('DeviceProtection'),
                'TechSupport': request.POST.get('TechSupport'),
                'StreamingTV': request.POST.get('StreamingTV'),
                'StreamingMovies': request.POST.get('StreamingMovies'),
                'Contract': request.POST.get('Contract'),
                'PaperlessBilling': request.POST.get('PaperlessBilling'),
                'PaymentMethod': request.POST.get('PaymentMethod'),
                'MonthlyCharges': float(request.POST.get('MonthlyCharges')),
                'TotalCharges': float(request.POST.get('TotalCharges'))
            }

            # Convert input into DataFrame
            input_df = pd.DataFrame([data])

            # Predict churn probability
            probability = model.predict_proba(input_df)[0][1]

            # Apply selected threshold
            if probability >= threshold:
                prediction = "Likely to Churn"
            else:
                prediction = "Unlikely to Churn"

            # Convert probability to percentage
            probability_percentage = round(probability * 100, 2)

            # Send result to template
            context = {
                'prediction': prediction,
                'probability': probability_percentage,
                'customer_data': data
            }

            return render(request, 'predictor/result.html', context)

        except Exception as e:

            return render(request, 'predictor/predict.html', {
                'error': str(e)
            })


def predict(request):

    if request.method == 'GET':
        return render(request, 'predictor/predict.html')

    if request.method == 'POST':

        try:
            # Collect customer input
            data = {
                'gender': request.POST.get('gender'),
                'SeniorCitizen': request.POST.get('SeniorCitizen'),
                'Partner': request.POST.get('Partner'),
                'Dependents': request.POST.get('Dependents'),
                'tenure': int(request.POST.get('tenure')),
                'PhoneService': request.POST.get('PhoneService'),
                'MultipleLines': request.POST.get('MultipleLines'),
                'InternetService': request.POST.get('InternetService'),
                'OnlineSecurity': request.POST.get('OnlineSecurity'),
                'OnlineBackup': request.POST.get('OnlineBackup'),
                'DeviceProtection': request.POST.get('DeviceProtection'),
                'TechSupport': request.POST.get('TechSupport'),
                'StreamingTV': request.POST.get('StreamingTV'),
                'StreamingMovies': request.POST.get('StreamingMovies'),
                'Contract': request.POST.get('Contract'),
                'PaperlessBilling': request.POST.get('PaperlessBilling'),
                'PaymentMethod': request.POST.get('PaymentMethod'),
                'MonthlyCharges': float(request.POST.get('MonthlyCharges')),
                'TotalCharges': float(request.POST.get('TotalCharges'))
            }

            # Convert input into DataFrame
            input_df = pd.DataFrame([data])

            # Predict churn probability
            probability = model.predict_proba(input_df)[0][1]

            # Apply threshold
            if probability >= threshold:
                prediction = "Likely to Churn"
            else:
                prediction = "Unlikely to Churn"

            probability_percentage = round(probability * 100, 2)

            # Categorize risk
            if probability_percentage < 30:
                risk_level = "Low Risk"
                recommendation = (
                    "Maintain regular engagement and continue providing "
                    "good service."
                )

            elif probability_percentage < 60:
                risk_level = "Moderate Risk"
                recommendation = (
                    "Monitor customer satisfaction and consider "
                    "targeted engagement."
                )

            else:
                risk_level = "High Risk"
                recommendation = (
                    "Consider personalized retention offers or "
                    "proactive customer support."
                )

            # Identify customer characteristics for AI analysis
            customer_factors = []

            if data['Contract'] == 'Month-to-month':
                customer_factors.append("Month-to-month contract")

            if data['tenure'] <= 12:
                customer_factors.append("Short customer tenure")

            if data['PaymentMethod'] == 'Electronic check':
                customer_factors.append("Uses electronic check payment")

            if data['OnlineSecurity'] == 'No':
                customer_factors.append("Does not have online security")

            if data['TechSupport'] == 'No':
                customer_factors.append("Does not have technical support")

            if data['MonthlyCharges'] >= 75:
                customer_factors.append("Relatively high monthly charges")

            if not customer_factors:
                customer_factors.append(
                    "No obvious retention concerns identified "
                    "from these simple rules"
                )

            # Generate AI retention advice
            ai_advice, ai_error = generate_retention_advice(
                customer_data=data,
                prediction=prediction,
                probability=probability_percentage,
                risk_category=risk_level,
                important_factors=customer_factors
            )

            # Send results to template
            context = {
                'prediction': prediction,
                'probability': probability_percentage,
                'risk_level': risk_level,
                'recommendation': recommendation,
                'customer_data': data,
                'ai_advice': ai_advice,
                'ai_error': ai_error,
            }

            return render(
                request,
                'predictor/result.html',
                context
            )

        except Exception as e:

            return render(request, 'predictor/predict.html', {
                'error': str(e)
            })
            return render(request, 'predictor/result.html', context)

        except Exception as e:

            return render(request, 'predictor/predict.html', {
                'error': str(e)
            })
        
def dashboard(request):
    model_results = [
        {
            'name': 'Logistic Regression',
            'accuracy': 75.70,
            'precision': 52.91,
            'recall': 77.43,
            'f1': 62.85,
            'auc': 84.00,
        },
        {
            'name': 'Random Forest',
            'accuracy': 77.46,
            'precision': 57.29,
            'recall': 59.87,
            'f1': 58.48,
            'auc': 81.56,
        },
        {
            'name': 'SVM',
            'accuracy': 76.13,
            'precision': 53.87,
            'recall': 71.16,
            'f1': 61.22,
            'auc': 81.58,
        },
        {
            'name': 'XGBoost',
            'accuracy': 75.97,
            'precision': 54.40,
            'recall': 59.12,
            'f1': 56.63,
            'auc': 80.42,
        },
        {
            'name': 'KNN',
            'accuracy': 71.36,
            'precision': 47.44,
            'recall': 72.58,
            'f1': 57.37,
            'auc': 77.91,
        },
        {
            'name': 'Decision Tree',
            'accuracy': 71.80,
            'precision': 47.46,
            'recall': 57.36,
            'f1': 51.87,
            'auc': 67.26,
        },
    ]

    context = {
        'model_results': model_results,
        'test_accuracy': 75.73,
        'test_precision': 53.17,
        'test_recall': 71.66,
        'test_f1': 61.05,
        'test_auc': 83.17,
        'threshold': 0.55,
        'tn': 799,
        'fp': 236,
        'fn': 106,
        'tp': 268,
    }

    return render(request, 'predictor/dashboard.html', context)


def analytics(request):
    context = {
        'total_customers': 7043,
        'churned_customers': 1869,
        'retained_customers': 5174,
        'churn_rate': 26.54,
        'retention_rate': 73.46,

        'contract_data': [
            {'name': 'Month-to-month', 'rate': 42.71, 'count': 3875},
            {'name': 'One year', 'rate': 11.27, 'count': 1473},
            {'name': 'Two year', 'rate': 2.83, 'count': 1695},
        ],

        'tenure_data': [
            {'name': 'Churned Customers', 'months': 17.98},
            {'name': 'Retained Customers', 'months': 37.57},
        ],

        'internet_data': [
            {'name': 'Fiber optic', 'rate': 41.89},
            {'name': 'DSL', 'rate': 18.96},
            {'name': 'No Internet', 'rate': 7.41},
        ],
    }

    return render(request, 'predictor/analytics.html', context)


def explainability(request):

    features = get_model_explainability()

    positive_features = [
        feature for feature in features
        if feature["impact"] == "Positive"
    ]

    negative_features = [
        feature for feature in features
        if feature["impact"] == "Negative"
    ]

    # Select top 10 features by absolute coefficient magnitude
    top_features = features[:10]

    chart_labels = [
        feature["feature"]
        for feature in top_features
    ]

    chart_values = [
        feature["coefficient"]
        for feature in top_features
    ]

    context = {
        "features": features,
        "positive_features": positive_features,
        "negative_features": negative_features,

        # Chart data
        "chart_labels": json.dumps(chart_labels),
        "chart_values": json.dumps(chart_values),
    }

    return render(
        request,
        "predictor/explainability.html",
        context
    )