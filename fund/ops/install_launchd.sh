#!/bin/bash
# Installs the four launchd jobs (local time). Re-run after moving the folder.
# Uninstall: ops/install_launchd.sh --uninstall
set -eu
DIR="$(cd "$(dirname "$0")/.." && pwd)"
LA="$HOME/Library/LaunchAgents"
jobs=("engine:<key>Hour</key><integer>1</integer><key>Minute</key><integer>30</integer>"
      "monitor:<key>Minute</key><integer>15</integer>"
      "brief:<key>Hour</key><integer>7</integer><key>Minute</key><integer>0</integer>"
      "research:<key>Weekday</key><integer>0</integer><key>Hour</key><integer>4</integer><key>Minute</key><integer>0</integer>")
for j in "${jobs[@]}"; do
  name="${j%%:*}"; cal="${j#*:}"; label="com.ander.abcfund.$name"; plist="$LA/$label.plist"
  launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
  rm -f "$plist"
  [ "${1:-}" = "--uninstall" ] && { echo "removed $label"; continue; }
  cat > "$plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array><string>$DIR/ops/run.sh</string><string>$name</string></array>
  <key>StartCalendarInterval</key><dict>$cal</dict>
  <key>StandardErrorPath</key><string>$DIR/journal/launchd-$name.err</string>
</dict></plist>
P
  launchctl bootstrap "gui/$(id -u)" "$plist"
  echo "installed $label"
done
