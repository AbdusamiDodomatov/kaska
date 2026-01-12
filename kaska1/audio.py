import os
import sys
from contextlib import contextmanager

# Глушилка для C-библиотек (ALSA/JACK)
@contextmanager
def ignore_stderr():
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    sys.stderr.flush()
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)

import os
import io
import wave
try:
    import pyaudio
except ImportError:
    print("⚠️ PyAudio not found. Audio features will be disabled.")
    pyaudio = None
import subprocess
import torch
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_LLM = "gemini-2.0-flash"
MODEL_TTS = "gemini-2.5-flash-preview-tts"
TTS_VOICE = "Kore"

client = genai.Client(api_key=API_KEY)

print("[Init] Loading Silero VAD model")
model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False,
    trust_repo=True
)

(get_speech_ts, _, read_audio, _, _) = utils

# 1. Запись (Silero VAD + BytesIO)
def record_audio_vad(sample_rate=16000):

    CHUNK = 512
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    
    with ignore_stderr():
        p = pyaudio.PyAudio()
        
        
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=sample_rate,
                    input=True,
                    frames_per_buffer=CHUNK)

    print("\n[1/3] 🎤 Listening")

    audio_buffer = []
    speaking = False
    silence_counter = 0
    # CHUNK = 512 сэмплов
    # sample_rate = 16000 Гц
    # 512 / 16000 = 0.032 секунды (32 мс)
    # 40 * 0.032 = 1.28 секунды
    SILENCE_THRESHOLD = 40  # Кол-во чанков тишины для остановки
    SPEECH_THRESHOLD = 0.4  # Порог уверенности модели

    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_buffer.append(data)
        
        # Конвертация для Silero (Int16 -> Float32)
        audio_int16 = np.frombuffer(data, np.int16)
        audio_float32 = torch.from_numpy(audio_int16.astype(np.float32) / 32768.0)

        # Проверка голоса
        with torch.no_grad():
            speech_prob = model(audio_float32, sample_rate).item()

        if speech_prob > SPEECH_THRESHOLD:
            if not speaking:
                print("      🔹 Speech detected")
                speaking = True
            silence_counter = 0
        else:
            if speaking:
                silence_counter += 1
                if silence_counter > SILENCE_THRESHOLD:
                    print("      ⏹️ Silence detected. Stopping.")
                    break

    stream.stop_stream()
    stream.close()
    p.terminate()

    # Сохранение в RAM (BytesIO)
    wav_io = io.BytesIO()
    with wave.open(wav_io, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(sample_rate)
        wf.writeframes(b''.join(audio_buffer))
    
    wav_io.seek(0)
    return wav_io.read()

# 2. Audio-To-Text-Answer (STT + LLM)
def generate_answer_from_audio(audio_bytes):
    print("[2/3] 🧠 Listening & Thinking")
    try:
        # Инструкция
        prompt = (
            """Audio tingla.
            1-qadam: User aytganlarini aytilgan tilda aniq yoz.
            2-qadam: O'zbek tilida qisqa va to'g'ridan-to'g'ri javob ber (maksimal ikkita jumla).
            Ushbu formatdan qat'iy foydalan:
            User: [transcription] | Bot: [answer]"""
        )

        response = client.models.generate_content(
            model=MODEL_LLM,
            contents=[
                types.Content(
                    parts=[
                        types.Part(inline_data=types.Blob(mime_type="audio/wav", data=audio_bytes)),
                        types.Part(text=prompt)
                    ]
                )
            ]
        )
        
        full_text = response.text.strip()
        
        if "|" in full_text and "User:" in full_text:
            parts = full_text.split("|")
            # Убираем "User:" и лишние пробелы
            user_said = parts[0].replace("User:", "").strip()
            # Убираем "Bot:" и лишние пробелы
            bot_answer = parts[1].replace("Bot:", "").strip()
            
            print(f"      📝 WAs said: \"{user_said}\"")
            print(f"      🤖 Answer:   \"{bot_answer}\"")
            
            return bot_answer
        else:
            print(f"      🤖 Answer (raw): \"{full_text}\"")
            return full_text
    except Exception as e:
        print(f"ERROR LLM: {e}")
        return None

# 3. TTS + Play (RAM -> Speaker)
def text_to_speech_stream(text):
    print("[3/3] 🗣️ Voice-over (Streaming)")
    try:
        tts_prompt = f"Iltimos, quyidagi matnni o'zbek tilida yozilganidek ovoz chiqarib o'qi: {text}"
        response = client.models.generate_content(
            model=MODEL_TTS,
            contents=tts_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=TTS_VOICE)
                    )
                )
            )
        )

        audio_data = None
        if response.candidates:
            for cand in response.candidates:
                if cand.content and cand.content.parts:
                    for part in cand.content.parts:
                        if part.inline_data:
                            audio_data = part.inline_data.data
                            break
                elif cand.finish_reason: 
                    print(f"TTS Blocked. Reason: {cand.finish_reason}")
        
        if not audio_data:
            print("Error: No audio data returned.")
            return
        
        with ignore_stderr():
            p = pyaudio.PyAudio()
            
        try:
            stream = p.open(format=pyaudio.paInt16,
                            channels=1,
                            rate=24000,
                            output=True)
            
            stream.write(audio_data)
            
            stream.stop_stream()
            stream.close()
        finally:
            p.terminate()

    except Exception as e:
        print(f"ERROR TTS: {e}")

if __name__ == "__main__":
    while True:
        user_audio_bytes = record_audio_vad()
        ai_text = generate_answer_from_audio(user_audio_bytes)
        
        if ai_text:
            text_to_speech_stream(ai_text) 
