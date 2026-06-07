#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# Research Paper Q&A System — One-Time Setup Script
# Run this ONCE before launching the app.
# ─────────────────────────────────────────────────────────────────

set -e

echo ""
echo "=================================================="
echo "  🔬 Research Paper Q&A System — Setup"
echo "=================================================="
echo ""

# Check Python version
PYTHON=$(command -v python3 || command -v python)
$PYTHON --version

echo ""
echo "📦 Installing dependencies..."
$PYTHON -m pip install --upgrade pip --quiet
$PYTHON -m pip install -r requirements.txt --quiet

echo ""
echo "🧠 Pre-downloading embedding model (all-MiniLM-L6-v2)..."
$PYTHON -c "
from sentence_transformers import SentenceTransformer
print('Downloading all-MiniLM-L6-v2...')
m = SentenceTransformer('all-MiniLM-L6-v2')
_ = m.encode(['test'], normalize_embeddings=True)
print('✅ Model ready!')
"

echo ""
echo "=================================================="
echo "  ✅ Setup complete!"
echo ""
echo "  Launch the app with:"
echo "  streamlit run app.py"
echo "=================================================="
echo ""
