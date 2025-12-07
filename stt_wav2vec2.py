import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

def stt_wav2vec2(audio_path):
    audio, sr = librosa.load(audio_path, sr=16000)
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt", padding="longest")

    with torch.no_grad():
        logits = model(inputs.input_values).logits

    ids = torch.argmax(logits, dim=-1)
    text = processor.decode(ids[0])
    return text
