#!/bin/bash
# Double-click to start Backtest Lab and open it in your browser.
# Closing this Terminal window stops the site.

cd "$(dirname "$0")" || exit 1
URL="http://localhost:8501"

# Already running? Just open the browser.
if curl -s "$URL/_stcore/health" >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python is not installed. Install it from python.org, then run this again."
  read -n 1 -s -r -p "Press any key to close..."
  exit 1
fi

# First run: install required libraries
if ! python3 -c "import streamlit, yfinance, plotly" >/dev/null 2>&1; then
  echo "First run: installing required libraries (1-2 minutes)..."
  python3 -m pip install --user -r requirements.txt \
    || python3 -m pip install --user --break-system-packages -r requirements.txt \
    || { echo "Installation failed. See the error above."; read -n 1 -s -r; exit 1; }
fi

# Skip Streamlit's first-run email prompt
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"

echo ""
echo "Opening Backtest Lab: $URL"
echo "Closing this window (or pressing Ctrl+C) stops the site."
echo ""
python3 -m streamlit run app.py --server.port 8501
