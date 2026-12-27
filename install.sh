#!/usr/bin/env bash
# ===================================================================
#  ComfyUI-Music-to-Video - dependency installer (Linux/macOS)
#  Geekatplay Studio - Vladimir Chopine
#
#  Run from inside the node folder, using the same Python that runs
#  ComfyUI (activate your venv first if you use one).
# ===================================================================
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "Installing with: $PY"
"$PY" -m pip install -r requirements.txt
if "$PY" -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
    "$PY" -m pip install -r requirements-cuda.txt
else
    echo "No NVIDIA build of torch found - skipping the CUDA packages."
fi

echo
echo "-------------------------------------------------------------------"
echo " ffmpeg check"
echo "-------------------------------------------------------------------"
echo " ffmpeg joins the clips and muxes your song into the final video."
for tool in ffmpeg ffprobe; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo " $tool : FOUND"
    else
        echo " $tool : NOT FOUND - install ffmpeg (apt install ffmpeg / brew install ffmpeg)"
    fi
done

echo
echo "Done. Restart ComfyUI, then open example_workflows/music_video_ALL_IN_ONE.json"
echo
echo "Thank you for your support! Star the project on GitHub and subscribe"
echo "on YouTube: @geekatplay  @geekatplay-ru  @v-code-studio"
