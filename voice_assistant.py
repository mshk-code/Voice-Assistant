"""
AI Voice Assistant (Gemini + offline voice)
Mic -> speech-to-text -> Gemini -> pyttsx3 voice -> speakers

Setup:
    pip install SpeechRecognition pyaudio python-dotenv google-genai pyttsx3

Create a .env file next to this script:
    GEMINI_API_KEY=your_key        # aistudio.google.com/apikey (free)
"""

import os

import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ---------- Config ----------
GEMINI_MODEL = "gemini-3.5-flash-lite"
VOICE_RATE = 175  # words per minute
EXIT_WORDS = {"exit", "quit", "stop", "goodbye", "bye"}

SYSTEM_PROMPT = (
    "You are a friendly voice assistant. Your replies are spoken aloud, "
    "so keep them short (1-3 sentences), conversational, and free of "
    "markdown, lists, or emojis."
)

# ---------- Clients ----------
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
chat = gemini.chats.create(
    model=GEMINI_MODEL,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=300,
    ),
)  # keeps conversation memory automatically
recognizer = sr.Recognizer()

VOICE_INDEX = 0  # try 1 for a different voice (e.g. female on Windows)


def listen() -> str | None:
    """Record from the microphone and return the transcribed text."""
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        print("\n🎤 Listening...")
        try:
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            return None

    try:
        text = recognizer.recognize_google(audio)
        print(f"You: {text}")
        return text
    except sr.UnknownValueError:
        print("(Couldn't understand, try again)")
    except sr.RequestError as e:
        print(f"Speech service error: {e}")
    return None


def think(user_text: str) -> str:
    """Send the message to Gemini and return its reply."""
    response = chat.send_message(user_text)
    reply = (response.text or "Sorry, I didn't catch that.").strip()
    print(f"Assistant: {reply}")
    return reply


def speak(text: str) -> None:
    """Speak the text out loud (offline, free)."""
    # A fresh engine each time avoids the Windows bug where the voice
    # only works once.
    engine = pyttsx3.init()
    engine.setProperty("rate", VOICE_RATE)
    voices = engine.getProperty("voices")
    if voices:
        engine.setProperty("voice", voices[min(VOICE_INDEX, len(voices) - 1)].id)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def main() -> None:
    print("Voice assistant ready. Say 'goodbye' to quit.")
    speak("Hi! I'm ready. What can I help you with?")

    while True:
        user_text = listen()
        if not user_text:
            continue
        if user_text.lower().strip(" .!") in EXIT_WORDS:
            speak("Goodbye!")
            break
        speak(think(user_text))


if __name__ == "__main__":
    main()
