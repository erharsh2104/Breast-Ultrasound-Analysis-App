import pandas as pd
import numpy as np
import os
import random
# from nexttoken import NextToken  # Unused import, commented out

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_CSV = os.path.join(DATA_DIR, "results_comparison.csv")

def get_analysis_summary():
    """
    Returns dataset statistics and analysis goals.
    """
    print("[BACKEND_START] get_analysis_summary")
    try:
        summary = {
            "dataset_name": "BUSI (Breast Ultrasound Images)",
            "classes": ["Normal", "Benign", "Malignant"],
            "total_images": 780,
            "class_distribution": {
                "Benign": 437,
                "Malignant": 210,
                "Normal": 133
            },
            "goals": [
                "Compare standard CNN vs Depthwise Separable CNN (DS-CNN).",
                "Evaluate strategies for class imbalance: Oversampling, Augmentation, Focal Loss.",
                "Optimize for Malignant recall to minimize false negatives."
            ]
        }
        print(f"[BACKEND_SUCCESS] get_analysis_summary returning stats for {summary['dataset_name']}")
        return summary
    except Exception as e:
        print(f"[BACKEND_ERROR] get_analysis_summary failed: {str(e)}")
        raise

def get_model_comparison():
    """
    Loads model performance results from results_comparison.csv.
    """
    print("[BACKEND_START] get_model_comparison")
    try:
        if not os.path.exists(RESULTS_CSV):
            print(f"[BACKEND_ERROR] CSV file not found at {RESULTS_CSV}")
            raise FileNotFoundError(f"Results file not found: {RESULTS_CSV}")
        
        df = pd.read_csv(RESULTS_CSV)
        results = df.to_dict(orient="records")
        print(f"[BACKEND_SUCCESS] get_model_comparison returning {len(results)} model results")
        return results
    except Exception as e:
        print(f"[BACKEND_ERROR] get_model_comparison failed: {str(e)}")
        raise

def get_model_architecture_info(model_type: str):
    """
    Returns architectural details for PlainCNN and DSCNN.
    """
    print(f"[BACKEND_START] get_model_architecture_info for model_type={model_type}")
    try:
        info_map = {
            "PlainCNN": {
                "name": "Pointwise / Plain CNN",
                "description": "Standard convolutional layer architecture where each filter looks at all input channels.",
                "parameters_scale": "High",
                "efficiency": "Standard",
                "key_features": [
                    "Uses standard 3x3 or 5x5 convolutions.",
                    "Higher computational cost per layer.",
                    "Serves as the baseline for comparison."
                ]
            },
            "DSCNN": {
                "name": "Depthwise Separable CNN",
                "description": "Efficient architecture that splits convolution into Depthwise (spatial) and Pointwise (channel) steps.",
                "parameters_scale": "Significantly Lower",
                "efficiency": "Highly Efficient",
                "key_features": [
                    "Drastically reduces parameters and FLOPs.",
                    "Inspired by MobileNet architecture.",
                    "Maintains comparable accuracy to larger models."
                ]
            }
        }
        
        result = info_map.get(model_type, info_map["PlainCNN"])
        print(f"[BACKEND_SUCCESS] get_model_architecture_info returning details for {result['name']}")
        return result
    except Exception as e:
        print(f"[BACKEND_ERROR] get_model_architecture_info failed: {str(e)}")
        raise

def simulate_prediction(image_class: str):
    """
    Mock prediction function for demo purposes.
    Simulates model output probabilities and confidence.
    """
    print(f"[BACKEND_START] simulate_prediction for image_class={image_class}")
    try:
        classes = ["Normal", "Benign", "Malignant"]
        
        # Determine "correct" index
        try:
            correct_idx = classes.index(image_class)
        except ValueError:
            correct_idx = 0 # Default to Normal
            
        # Generate some probabilities favoring the correct class
        probs = np.random.dirichlet(np.ones(3), size=1)[0].tolist()
        # Boost the target class probability to look realistic
        probs[correct_idx] = max(probs[correct_idx], 0.7 + random.uniform(0, 0.25))
        # Re-normalize
        probs = [p / sum(probs) for p in probs]
        
        # Determine prediction
        pred_idx = np.argmax(probs)
        prediction = classes[pred_idx]
        confidence = probs[pred_idx]
        
        result = {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
            "probabilities": {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))},
            "is_correct": prediction == image_class
        }
        
        print(f"[BACKEND_SUCCESS] simulate_prediction complete: pred={prediction}, conf={confidence}")
        return result
    except Exception as e:
        print(f"[BACKEND_ERROR] simulate_prediction failed: {str(e)}")
        raise

__all__ = ["get_analysis_summary", "get_model_comparison", "get_model_architecture_info", "simulate_prediction"]

# Flask Web Server Setup
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

@app.route('/api/call', methods=['POST'])
def api_call():
    """
    Generic JSON-RPC style endpoint for calling backend functions.
    Expected request body: { "func": "function_name", "args": {...} }
    """
    try:
        data = request.get_json()
        func_name = data.get('func')
        args = data.get('args', {})
        
        print(f"[API_REQUEST] func={func_name}, args={args}")
        
        # Get the function from this module
        if func_name not in globals():
            return jsonify({'error': f'Function {func_name} not found'}), 404
        
        func = globals()[func_name]
        
        # Call the function
        if args:
            result = func(**args)
        else:
            result = func()
        
        print(f"[API_RESPONSE] func={func_name}, success")
        return jsonify(result)
    except Exception as e:
        print(f"[API_ERROR] {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    print("Starting backend server on http://localhost:5000")
    app.run(debug=False, host='0.0.0.0', port=5000)
