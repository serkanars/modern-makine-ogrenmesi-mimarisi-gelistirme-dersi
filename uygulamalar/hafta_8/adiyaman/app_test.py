import requests

response = requests.post(
    url = "http://127.0.0.1:8000/prediction", json = {"alcohol": float(11.1), "color_intensity":float(5.2)}
)

print(response.json())