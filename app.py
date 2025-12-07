from flask import Flask, request, jsonify, send_from_directory
from preprocessing import preprocess_audio
from stt_sphinx import stt_sphinx
from stt_wav2vec2 import stt_wav2vec2
import os

app = Flask(__name__)

@app.route("/")
def home():
    return "Speech-to-Text API is running!"

@app.route("/mic")
def mic_page():
    return send_from_directory("static", "index.html")

@app.route("/speech-to-text", methods=["POST"])
def speech_to_text():
    # ---- Check file ----
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    raw_path = "input.wav"
    audio_file.save(raw_path)

    # ---- Preprocess ----
    processed_path = preprocess_audio(raw_path)

    # ---- Select Engine ----
    engine = request.form.get("engine", "wav2vec2")

    if engine == "sphinx":
        text = stt_sphinx(processed_path)
    else:
        text = stt_wav2vec2(processed_path)

    return jsonify({
        "engine_used": engine,
        "transcription": text
    })


if __name__ == "__main__":
    app.run(debug=True)
