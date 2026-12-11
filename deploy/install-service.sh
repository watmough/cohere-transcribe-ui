#!/bin/sh
# Install Media Summarizer as a systemd user service (Linux).
#   sh deploy/install-service.sh
# Creates ~/.config/media-summarizer/env (mode 600, with a random SUMMARIZER_TOKEN) if it doesn't
# exist, installs and starts the unit, and prints the sign-in link.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
conf="$HOME/.config/media-summarizer"
envfile="$conf/env"
unit_dir="$HOME/.config/systemd/user"

mkdir -p "$conf" "$unit_dir"
chmod 700 "$conf"
if [ ! -f "$envfile" ]; then
  token=$("$repo/.venv/bin/python" -c "import secrets; print(secrets.token_urlsafe(24))")
  umask 077
  sed "s/^SUMMARIZER_TOKEN=$/SUMMARIZER_TOKEN=$token/" "$repo/deploy/media-summarizer.env.example" > "$envfile"
  echo "Created $envfile (edit it to change settings)."
fi
chmod 600 "$envfile"

sed "s#@REPO@#$repo#g" "$repo/deploy/media-summarizer.service" > "$unit_dir/media-summarizer.service"
systemctl --user daemon-reload
systemctl --user enable --now media-summarizer.service
systemctl --user restart media-summarizer.service

port=$(sed -n 's/^SUMMARIZER_PORT=//p' "$envfile"); port=${port:-8790}
token=$(sed -n 's/^SUMMARIZER_TOKEN=//p' "$envfile")
echo
echo "Running: systemctl --user status media-summarizer    Logs: journalctl --user -u media-summarizer -f"
echo "Sign a browser in once with:  http://$(hostname):$port/?token=$token"
echo "Then install the bookmarklet: http://$(hostname):$port/bookmarklet"
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != "yes" ]; then
  echo
  echo "To keep it running when you're logged out and after reboots, run once:"
  echo "  sudo loginctl enable-linger $USER"
fi
