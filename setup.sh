#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  if command -v brew >/dev/null 2>&1; then
    brew install uv
  elif command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    echo "Error: install uv from https://docs.astral.sh/uv/ and re-run ./setup.sh" >&2
    exit 1
  fi
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing ffmpeg via Homebrew..."
    brew install ffmpeg
  elif command -v apt-get >/dev/null 2>&1; then
    echo "Error: ffmpeg is required. Install it with: sudo apt update && sudo apt install -y ffmpeg" >&2
    exit 1
  elif command -v dnf >/dev/null 2>&1; then
    echo "Error: ffmpeg is required. Install it with: sudo dnf install -y ffmpeg" >&2
    exit 1
  elif command -v pacman >/dev/null 2>&1; then
    echo "Error: ffmpeg is required. Install it with: sudo pacman -S ffmpeg" >&2
    exit 1
  else
    echo "Error: ffmpeg is required. Install it from https://ffmpeg.org/download.html and re-run ./setup.sh" >&2
    exit 1
  fi
fi

if ! command -v node >/dev/null 2>&1 && ! command -v deno >/dev/null 2>&1; then
  echo "Warning: neither node nor deno was found. Local audio files will work, but YouTube links require one of them (e.g. brew install node)."
fi

echo "Syncing Python environment..."
uv sync

echo "Verifying installation..."
uv run python -c "import barelytone.server"

echo ""
echo "Setup complete. Start Barelytone with:"
echo "  uv run python -m barelytone"
