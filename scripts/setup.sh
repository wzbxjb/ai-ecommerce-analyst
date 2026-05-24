#!/usr/bin/env bash
# =============================================================================
# AI E-commerce Analyst — One-Command Environment Setup
# =============================================================================
# Prerequisites: Docker, Python 3.10+, DeepSeek API key
# Usage: bash scripts/setup.sh
# =============================================================================
set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log()  { echo -e "${GREEN}[✓]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }
err()  { echo -e "${RED}[✗]${NC} $1"; exit 1; }

echo "================================================"
echo " AI E-commerce Analyst — Environment Setup"
echo "================================================"
echo ""

# --- 1. Check prerequisites ---
log "Checking prerequisites..."

command -v docker >/dev/null 2>&1 || err "Docker not found. Install: https://docs.docker.com/get-docker/"
log "Docker: $(docker --version)"

command -v python3 >/dev/null 2>&1 || err "Python 3 not found."
log "Python: $(python3 --version)"

# --- 2. Check DeepSeek API key ---
if [ ! -f .env ]; then
    cp .env.example .env
    warn "Created .env from template."
fi

if grep -q "sk-xxxxxxxx" .env 2>/dev/null; then
    warn "Please edit .env and add your DeepSeek API key:"
    warn "  DEEPSEEK_API_KEY=sk-your-key-here"
    warn "  Get one at: https://platform.deepseek.com/"
fi

# --- 3. Start Docker stack ---
log "Starting Docker services (Dify + PostgreSQL + Redis)..."
docker compose up -d 2>/dev/null || docker-compose up -d
log "Docker services starting..."

# --- 4. Wait for Dify ---
log "Waiting for Dify to be ready..."
for i in $(seq 1 30); do
    if curl -s http://localhost:5001/health >/dev/null 2>&1; then
        log "Dify API is ready!"
        break
    fi
    [ "$i" -eq 30 ] && warn "Dify not ready after 30s. Check: docker compose logs dify-api"
    sleep 2
done

# --- 5. Python environment ---
log "Setting up Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --quiet
log "Python dependencies installed"

# --- 6. Generate sample data ---
log "Generating sample e-commerce dataset (10,000 rows)..."
python scripts/generate_sample_data.py
log "Sample data ready: sample-data/ecommerce_orders_sample.csv"

# --- 7. Next steps ---
echo ""
echo "================================================"
echo " Setup Complete!"
echo "================================================"
echo ""
echo " Next steps:"
echo "  1. Open Dify:     http://localhost:3000"
echo "  2. Create admin account (first visit)"
echo "  3. Add DeepSeek model provider in Dify settings"
echo "  4. Studio → Import DSL → each file in dify-workflows/"
echo "  5. Copy workflow API keys to your .env file"
echo "  6. Start server:  python app/main.py"
echo "  7. Upload file:   curl -X POST http://localhost:8000/analyze ..."
echo ""
