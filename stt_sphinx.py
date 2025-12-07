import speech_recognition as sr

def stt_sphinx(audio_path):
    r = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio = r.record(source)

    try:
        return r.recognize_sphinx(audio)
    except Exception as e:
        return f"Error: {e}"
