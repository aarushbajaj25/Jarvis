# Jarvis — Local Private AI Assistant

A fully local, private, voice-activated AI assistant. No cloud. No tracking. Runs entirely on your own hardware.

## What it can do
- Wake on two claps
- Voice recognition via Whisper
- Text-to-speech via Kokoro TTS
- Web search via SearXNG (local, private, no limits)
- Browser automation for complex tasks
- Persistent memory across sessions via Obsidian vault
- Specialist AI agents via CrewAI (researcher, coder, scheduler, communicator)
- Instant opening of websites via voice command

## Requirements
- Windows 10/11
- Python 3.12
- Ollama with qwen2.5:3b and qwen2.5-coder:7b models
- Docker Desktop (for SearXNG local search)

## Installation

### 1. Install Ollama
Download from ollama.com and run:

    ollama pull qwen2.5:3b
    ollama pull qwen2.5-coder:7b

### 2. Install Python dependencies

    pip install faster-whisper kokoro-onnx sounddevice numpy requests browser-use langchain-ollama playwright crewai crewai-tools
    playwright install chromium

### 3. Download Kokoro TTS models
Place these two files in your Jarvis folder:
- kokoro-v1.0.onnx
- voices-v1.0.bin

Download from: https://github.com/thewh1teagle/kokoro-onnx/releases

### 4. Set up SearXNG

    docker run -d --name searxng -p 8888:8080 --restart always -v path/to/searxng-settings.yml:/etc/searxng/settings.yml searxng/searxng:latest

### 5. Run Jarvis

    python jarvis.py

## Architecture
- STT: faster-whisper (Whisper small, CPU)
- TTS: Kokoro ONNX (af_heart voice)
- Brain: Ollama + qwen2.5:3b
- Search: SearXNG (fully local, no API key needed)
- Browser: browser-use + Playwright
- Memory: Markdown vault (Obsidian compatible)
- Agents: CrewAI with researcher, coder, scheduler, communicator roles

## Privacy
Everything runs locally on your machine. No API keys required. No data is sent to any external server. Your conversations, memories, and searches stay on your hardware permanently.
