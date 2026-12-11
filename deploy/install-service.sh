#!/bin/sh
# Install Media Summarizer as a systemd user service (Linux).
#   sh deploy/install-service.sh
# Creates ~/.config/media-summarizer/env (mode 600) from the example if it doesn't exist, then
# installs and starts the unit. Set SUMMARIZER_EMAIL_PATTERN in it to say who may sign in.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
conf="$HOME/.config/media-summarizer"
envfile="$conf/env"
unit_dir="$HOME/.config/systemd/user"

mkdir -p "$conf" "$unit_dir"
chmod 700 "$conf"
if [ ! -f "$envfile" ]; then
  umask 077
  cp "$repo/deploy/media-summarizer.env.example" "$envfile"
  echo "Created $envfile (edit it to change settings)."
fi
chmod 600 "$envfile"

sed "s#@REPO@#$repo#g" "$repo/deploy/media-summarizer.service" > "$unit_dir/media-summarizer.service"
systemctl --user daemon-reload
systemctl --user enable --now media-summarizer.service
systemctl --user restart media-summarizer.service

port=$(sed -n 's/^SUMMARIZER_PORT=//p' "$envfile"); port=${port:-8537}
echo
echo "Running: systemctl --user status media-summarizer    Logs: journalctl --user -u media-summarizer -f"
if ! grep -q "^SUMMARIZER_EMAIL_PATTERN=..*" "$envfile"; then
  echo
  echo "Next: set SUMMARIZER_EMAIL_PATTERN in $envfile (who may sign in), then"
  echo "  systemctl --user restart media-summarizer"
  echo "Until then every page shows a setup page."
fi
echo "Sign in with your email address at http://$(hostname):$port/ and drag the bookmarklet from the top of the page."
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != "yes" ]; then
  echo
  echo "To keep it running when you're logged out and after reboots, run once:"
  echo "  sudo loginctl enable-linger $USER"
fi
