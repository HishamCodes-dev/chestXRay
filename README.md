# chestXRay

A Flask web app that reads a chest X-ray image and classifies it as normal or pneumonia with a Keras model.

There is no hosted demo. The app needs TensorFlow and the 21 MB model file, so it runs locally: see Run locally below.

## What it does

- Upload a chest X-ray as PNG, JPG, JPEG or WEBP, up to 10 MB
- The image is resized to 224x224, preprocessed for MobileNetV2 and passed through the model
- The page shows the label, the probability for each class, and a short note in Arabic
- If the probability is within 0.10 of the decision threshold the result is "Uncertain" instead of a label, so borderline images are not forced into a class
- The model file and the threshold are read from `model_config.json`

This is a research and demo tool. It is not a diagnostic device, and its output is not medical advice.

## Stack

- Python, Flask, Gunicorn
- TensorFlow and Keras (MobileNetV2 transfer learning)
- HTML and CSS templates, Arabic interface, right to left
- `render.yaml` for deployment on Render

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## Files

- `app.py` routes and prediction code
- `model_config.json` model filename and decision threshold
- `improved_chest_xray_model.keras` the trained model (21 MB)
- `templates/index.html` and `static/style.css` the upload page and styles
- `render.yaml` deploy config
