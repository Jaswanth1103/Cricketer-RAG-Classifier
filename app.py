from flask import Flask, request, jsonify, render_template
import utils
import rag_pipeline
import os
from werkzeug.exceptions import RequestEntityTooLarge
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB

# Load classification model
utils.load_saved_artifacts()

@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(e):
    return jsonify({"error": "File too large. Maximum allowed size is 10 MB."}), 413

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/classify_and_describe', methods=['POST'])
def classify_and_describe():
    image_data = request.form.get('image_data')
    if not image_data:
        return jsonify({"error": "No image data received"}), 400

    # Step 1: Classify cricketer
    classification_result = utils.classify_image(image_data)
    if not classification_result or "error" in classification_result[0]:
        return jsonify({"error": classification_result[0].get("error", "Could not classify image")}), 400

    predicted_name = classification_result[0]["class"]

    # Step 2: Get description using FAISS
    try:
        full_details = rag_pipeline.answer_query(predicted_name)
    except Exception as e:
        full_details = {"description": f"Could not retrieve description: {str(e)}",
                        "stats": "",
                        "greatest_match": "",
                        "achievements": ""}

    response = {
        "predicted_name": predicted_name,
        "image_data": image_data,
        "description": full_details.get("description", ""),
        "stats": full_details.get("stats", ""),
        "greatest_match": full_details.get("greatest_match", ""),
        "achievements": full_details.get("achievements", ""),
        "classification_details": classification_result[0]
    }
    return jsonify(response)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
