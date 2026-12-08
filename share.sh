#!/bin/zsh
# Share the app from this computer, with every feature, through a free Cloudflare link (see README).
#   ./share.sh          makes a random access code
#   ./share.sh mycode   uses your own access code
# Visitors change nothing: their files and corrections are not kept. Ctrl+C stops sharing.
cd "$(dirname "$0")"
command -v cloudflared >/dev/null || { echo "Install the link tool once:  brew install cloudflared"; exit 1; }
CODE=${1:-$(LC_ALL=C tr -dc 'a-z0-9' </dev/urandom | head -c 6)}
mkdir -p output
SHARED_DEMO=1 SHARE_CODE="$CODE" .venv/bin/streamlit run src/app.py --server.headless true --server.port 8502 \
    > output/share_app.log 2>&1 &
APP=$!
cloudflared tunnel --no-autoupdate --url http://localhost:8502 > output/share_link.log 2>&1 &
LINK=$!
trap 'kill $APP $LINK 2>/dev/null; echo "Sharing stopped."' EXIT INT TERM
URL=""
for i in {1..40}; do
    URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' output/share_link.log | head -1)
    [[ -n "$URL" ]] && break
    sleep 1
done
[[ -z "$URL" ]] && { echo "No link yet - see output/share_link.log"; exit 1; }
echo ""
echo "  Send people this link:  $URL"
echo "  and this access code:   $CODE"
echo ""
echo "  It works while this window stays open (the laptop won't go to sleep). Ctrl+C stops sharing."
caffeinate -dims -w $LINK
