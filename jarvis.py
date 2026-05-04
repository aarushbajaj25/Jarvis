import os
import time
import asyncio
import threading
import requests
import webbrowser
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from browser_use import Agent as BrowserAgent, ChatOllama as BrowserChatOllama
from langchain_ollama import ChatOllama
from agents import run_crew_task
from datetime import datetime

# ============ CONFIG ============
SEARXNG_URL = "http://localhost:8888"
CLAP_THRESHOLD = 0.3
SAMPLE_RATE = 16000
JARVIS_FOLDER = r"D:\Jarvis"
VAULT_FOLDER = r"D:\Jarvis\vault"
TTS_SPEED = 1.3
SILENCE_SECONDS = 2.0

QUICK_SITES = {
    "youtube": "https://youtube.com",
    "google": "https://google.com",
    "gmail": "https://gmail.com",
    "whatsapp": "https://web.whatsapp.com",
    "instagram": "https://instagram.com",
    "twitter": "https://twitter.com",
    "facebook": "https://facebook.com",
    "netflix": "https://netflix.com",
    "amazon": "https://amazon.in",
    "reddit": "https://reddit.com",
    "github": "https://github.com",
    "linkedin": "https://linkedin.com",
    "maps": "https://maps.google.com",
    "translate": "https://translate.google.com",
}

os.makedirs(VAULT_FOLDER, exist_ok=True)

# ============ LOAD MODELS ============
print("Jarvis is starting...")
print("Loading speech recognition...")
whisper = WhisperModel("small", device="cpu", compute_type="int8")

print("Loading text to speech...")
os.chdir(JARVIS_FOLDER)
kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

print("Connecting to Ollama...")
llm_browser = BrowserChatOllama(model="qwen2.5:3b", ollama_options={"num_ctx": 8192})
llm = ChatOllama(model="qwen2.5:3b", num_ctx=8192)

# ============ SPEAK ============
stop_speaking = threading.Event()

def speak(text):
    stop_speaking.clear()
    print(f"Jarvis: {text}")
    try:
        samples, sr = kokoro.create(text, voice="af_heart", speed=TTS_SPEED, lang="en-us")
        sd.play(samples, sr)
        sd.wait()
    except Exception as e:
        print(f"TTS error: {e}")

# ============ LISTEN WITH SILENCE DETECTION ============
def listen():
    chunk_size = int(SAMPLE_RATE * 0.1)
    silence_chunks = int(SILENCE_SECONDS / 0.1)
    print("Listening... (speak now)")

    audio_chunks = []
    silent_count = 0
    speaking = False
    max_wait = int(10 / 0.1)

    for _ in range(max_wait):
        audio = sd.rec(chunk_size, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        chunk = audio.flatten()
        peak = np.max(np.abs(chunk))

        if peak > 0.02:
            speaking = True
            silent_count = 0
            audio_chunks.append(chunk)
        elif speaking:
            silent_count += 1
            audio_chunks.append(chunk)
            if silent_count >= silence_chunks:
                break

    if not audio_chunks:
        return ""

    full_audio = np.concatenate(audio_chunks)
    segments, _ = whisper.transcribe(full_audio, language="en", beam_size=5)
    text = " ".join([s.text for s in segments]).strip()
    print(f"You said: {text}")
    return text

# ============ CLAP DETECTION ============
def detect_claps():
    chunk = int(SAMPLE_RATE * 0.05)
    print("Waiting for two claps...")
    clap_times = []
    while True:
        audio = sd.rec(chunk, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        peak = np.max(np.abs(audio))
        now = time.time()
        if peak > CLAP_THRESHOLD:
            clap_times.append(now)
            clap_times = [t for t in clap_times if now - t < 2.0]
            print(f"Clap detected! Count: {len(clap_times)}")
            if len(clap_times) >= 2:
                clap_times = []
                return True

# ============ SEARCH ============
def searxng_search(query):
    try:
        r = requests.get(
            f"{SEARXNG_URL}/search",
            params={"q": query, "format": "json"},
            headers={"Accept": "application/json"},
            timeout=10
        )
        if r.status_code != 200:
            return f"Search returned status {r.status_code}"
        results = r.json().get("results", [])
        summary = []
        for item in results[:3]:
            title = item.get("title", "")
            content = item.get("content", "")
            summary.append(f"{title}: {content}")
        return "\n".join(summary) if summary else "No results found"
    except Exception as e:
        return f"Search failed: {e}"

# ============ BROWSER ============
async def browser_task(task):
    try:
        agent = BrowserAgent(
            task=task,
            llm=llm_browser,
            max_actions_per_step=3,
        )
        result = await agent.run(max_steps=10)
        return str(result)
    except Exception as e:
        return f"Browser task failed: {e}"

# ============ MEMORY ============
def save_memory(topic, content):
    date = datetime.now().strftime("%Y-%m-%d")
    filename = os.path.join(VAULT_FOLDER, f"{topic}.md")
    with open(filename, "a", encoding="utf-8") as f:
        f.write(f"\n## {date}\n{content}\n")

def recall_memory(topic):
    filename = os.path.join(VAULT_FOLDER, f"{topic}.md")
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    return ""

def search_memory(query):
    query_lower = query.lower()
    matches = []
    try:
        for f in os.listdir(VAULT_FOLDER):
            if f.endswith(".md"):
                path = os.path.join(VAULT_FOLDER, f)
                with open(path, "r", encoding="utf-8") as file:
                    content = file.read()
                    if query_lower in content.lower():
                        for para in content.split("\n\n"):
                            if query_lower in para.lower():
                                matches.append(f"From {f}: {para[:300]}")
    except Exception:
        pass
    return "\n\n".join(matches[:3]) if matches else ""

def log_conversation(user_input, jarvis_response):
    date = datetime.now().strftime("%Y-%m-%d")
    filename = os.path.join(VAULT_FOLDER, f"journal-{date}.md")
    t = datetime.now().strftime("%H:%M")
    with open(filename, "a", encoding="utf-8") as f:
        f.write(f"\n**{t}** You: {user_input}\n**{t}** Jarvis: {jarvis_response}\n")

def auto_extract_facts(user_input):
    try:
        prompt = f"""Analyse this message. If it contains a fact about the user (preference, plan, personal info), extract it as one short sentence. If nothing worth saving, respond with NONE only.

Message: {user_input}

Fact (or NONE):"""
        response = llm.invoke(prompt)
        fact = response.content.strip() if hasattr(response, "content") else str(response).strip()
        if fact and fact.upper() != "NONE" and len(fact) < 300:
            save_memory("auto-facts", fact)
    except Exception:
        pass

# ============ COMMAND HANDLER ============
def handle_command(command):
    cmd = command.lower().strip()

    stop_speaking.set()

    # Exit
    if any(w in cmd for w in ["goodbye", "bye", "stop jarvis", "exit", "shut down"]):
        return "EXIT"

    # Complex multi-step tasks go to the crew
    if any(w in cmd for w in ["research", "analyse", "write code", "draft email", "draft message", "create a report"]):
        return run_crew_task(command)

    # Memory recall
    if any(w in cmd for w in ["what do you remember", "do you know about me", "recall", "what have i told you"]):
        result = search_memory(command)
        if result:
            return result
        memories = recall_memory("memories")
        facts = recall_memory("auto-facts")
        if memories or facts:
            return f"Here's what I remember: {memories[-500:]} {facts[-300:]}"
        return "I don't have anything saved about that yet."

    # Memory save
    if cmd.startswith("remember"):
        fact = command[8:].strip()
        if fact:
            save_memory("memories", fact)
            return "Got it, I'll remember that."

    # Quick site opens
    for site, url in QUICK_SITES.items():
        if site in cmd and any(w in cmd for w in ["open", "go to", "launch", "visit", "take me to"]):
            webbrowser.open(url)
            return f"Opening {site}."

    # Web search
    if any(w in cmd for w in ["search for", "look up", "find out", "tell me about", "what is", "who is", "how to", "news about"]):
        result = searxng_search(command)
        return f"Here's what I found: {result[:600]}"

    # Complex browser tasks
    if any(w in cmd for w in ["book", "order", "buy", "find and", "navigate to", "browse"]):
        return asyncio.run(browser_task(command))

    # General conversation
    try:
        memories = recall_memory("memories")[-1000:]
        facts = recall_memory("auto-facts")[-500:]
        relevant = search_memory(command)

        context = f"""You are Jarvis, a helpful local AI assistant. Be brief - 1-3 sentences maximum.

What you know about the user:
{memories}
{facts}
{relevant}

User: {command}

Brief response:"""

        response = llm.invoke(context)
        reply = response.content if hasattr(response, "content") else str(response)

        auto_extract_facts(command)
        log_conversation(command, reply)

        return reply.strip()
    except Exception as e:
        return f"I encountered an error: {e}"

# ============ MAIN LOOP ============
if __name__ == "__main__":
    speak("Jarvis ready. Clap twice to wake me.")
    while True:
        try:
            detect_claps()
            speak("Hello sir. What can I do for you?")

            active = True
            while active:
                command = listen()

                if not command or len(command.strip()) < 2:
                    continue

                response = handle_command(command)

                if response == "EXIT":
                    speak("Goodbye sir.")
                    active = False
                    break

                t = threading.Thread(target=speak, args=(response[:600],))
                t.daemon = True
                t.start()

        except KeyboardInterrupt:
            speak("Shutting down. Goodbye sir.")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue
