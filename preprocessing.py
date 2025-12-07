import numpy as np
import noisereduce as nr
import soundfile as sf
import librosa

def preprocess_audio(input_path, output_path="processed.wav"):
    audio, sr = librosa.load(input_path, sr=16000)
    reduced_noise = nr.reduce_noise(y=audio, sr=sr)
    sf.write(output_path, reduced_noise, sr)
    return output_path
