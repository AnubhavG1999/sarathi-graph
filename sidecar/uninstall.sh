#!/bin/zsh
# Remove the sarathi-embed sidecar completely (see README.md "Undo / uninstall").
set -uo pipefail

launchctl bootout "gui/$UID/ai.sarathi.embed" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/ai.sarathi.embed.plist"
rm -rf "$HOME/.hermes/tools/sarathi-embed"
rm -f "$HOME/.hermes/run/sarathi-embed.sock"
rm -f "$HOME"/.hermes/cache/sarathi-graph/emb-*.json
echo "sarathi-embed removed (logs kept in ~/.hermes/logs/sarathi-embed*.log)"
