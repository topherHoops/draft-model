#!/bin/bash
# Sets up the nightly update to run at 11:59 PM every night on this Mac.
#
#   bash install_nightly.sh            install (or reinstall) the nightly job
#   bash install_nightly.sh remove     turn it off
#
# Run it from the draft-model folder.

set -e
PROJECT="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.draftmodel.nightly"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PY="$PROJECT/.venv/bin/python"

if [ "$1" = "remove" ]; then
  launchctl unload "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Nightly update removed."
  exit 0
fi

if [ ! -x "$PY" ]; then
  echo "Can't find $PY. Run this from the draft-model folder after setting up .venv."
  exit 1
fi

mkdir -p "$HOME/Library/LaunchAgents" "$PROJECT/logs"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PY</string>
    <string>$PROJECT/src/nightly.py</string>
  </array>
  <key>WorkingDirectory</key><string>$PROJECT/src</string>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key><integer>23</integer>
    <key>Minute</key><integer>59</integer>
  </dict>
  <key>StandardOutPath</key><string>$PROJECT/logs/launchd.out.log</string>
  <key>StandardErrorPath</key><string>$PROJECT/logs/launchd.err.log</string>
</dict>
</plist>
EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "Installed. The board will update every night at 11:59 PM."
echo
echo "Next: do a test run now so macOS can ask for Downloads access while you're here:"
echo "  launchctl start $LABEL"
echo "Then check the log:"
echo "  tail -20 $PROJECT/logs/nightly.log"
