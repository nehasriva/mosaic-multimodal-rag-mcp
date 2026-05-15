#!/usr/bin/env bash
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

echo -e "${CYAN}Mosaic Multimodal RAG — Setup${NC}\n"

# Python 3.10+
if ! command -v python3 &>/dev/null; then
  echo -e "${RED}Error: python3 not found. Install Python 3.10+.${NC}"; exit 1
fi
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
REQUIRED="3.10"
if python3 -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)" 2>/dev/null; then
  echo -e "${GREEN}✓ Python ${PY_VER}${NC}"
else
  echo -e "${RED}Error: Python ${REQUIRED}+ required (found ${PY_VER}).${NC}"; exit 1
fi

# FFmpeg (required for video/audio)
if ! command -v ffmpeg &>/dev/null || ! command -v ffprobe &>/dev/null; then
  echo -e "${YELLOW}⚠ FFmpeg not found. Video and audio ingestion will be unavailable.${NC}"
  echo -e "  Install: brew install ffmpeg  (macOS) | apt install ffmpeg  (Ubuntu)"
else
  echo -e "${GREEN}✓ FFmpeg $(ffmpeg -version 2>&1 | head -1 | awk '{print $3}')${NC}"
fi

# Virtual environment
if [ ! -d ".venv" ]; then
  echo -e "\nCreating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

echo -e "\nInstalling dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -e ".[dev]"
echo -e "${GREEN}✓ Dependencies installed${NC}"

# .env from example
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo -e "\n${YELLOW}Created .env from .env.example${NC}"
fi

# API key prompt
if grep -q "your-api-key-here" .env 2>/dev/null; then
  echo -e "\n${CYAN}Enter your Gemini API key${NC} (get one at https://aistudio.google.com/app/apikey):"
  read -r -p "GEMINI_API_KEY: " API_KEY
  if [ -n "$API_KEY" ]; then
    sed -i.bak "s/your-api-key-here/${API_KEY}/" .env && rm -f .env.bak
    echo -e "${GREEN}✓ API key saved to .env${NC}"
  else
    echo -e "${YELLOW}Skipped. Set GEMINI_API_KEY in .env before using Mosaic.${NC}"
  fi
fi

# Validate the key works
echo -e "\nValidating API key..."
if python3 -c "
import os, sys
from dotenv import load_dotenv
load_dotenv()
key = os.getenv('GEMINI_API_KEY', '')
if not key or key == 'your-api-key-here':
    print('No key set')
    sys.exit(1)
from google import genai
client = genai.Client(api_key=key)
client.models.list()
print('ok')
" 2>/dev/null | grep -q "ok"; then
  echo -e "${GREEN}✓ API key valid${NC}"
else
  echo -e "${YELLOW}⚠ Could not validate API key. Check GEMINI_API_KEY in .env.${NC}"
fi

echo -e "\n${GREEN}Setup complete!${NC}"
echo -e "\nQuick start:"
echo -e "  source .venv/bin/activate"
echo -e "  mosaic ingest /path/to/your/files"
echo -e "  mosaic query \"your question here\""
echo -e "\nFor Claude Code MCP integration, see README.md"
