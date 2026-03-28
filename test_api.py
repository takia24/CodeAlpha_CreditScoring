import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "income": 60000,
    "age": 30,
    "loan_amount": 20000,
    "credit_score": 720
}

response = requests.post(url, json=data)
print(response.json())