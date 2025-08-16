
from flask import Flask, request, jsonify
from flask_cors import CORS # pyright: ignore[reportMissingModuleSource]
import pickle
import os
import numpy as np

app = Flask(__name__)
CORS(app, resources={r"/predict": {"origins": ["http://smart-disease-predictor-509.web.app", "https://smart-disease-backend.onrender.com"]}})

with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        input_data = [
            data['pregnancies'],
            data['glucose'],
            data['bloodPressure'],
            data['skinThickness'],
            data['insulin'],
            data['bmi'],
            data['diabetesPedigreeFunction'],
            data['age']
        ]
        input_array = np.array([input_data])
        prediction = model.predict(input_array)[0]
        result = 'High Risk' if prediction == 1 else 'Low Risk'
        return jsonify({'prediction': str(result)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
