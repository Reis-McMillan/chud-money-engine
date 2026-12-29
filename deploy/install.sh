#!/usr/bin/env bash
# Installs the engine as a systemd service, in paper mode unless the config and unit say otherwise.
# Run from the repository root after `cargo build --release`. Does not start or enable the service.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
test -x "$here/target/release/engine" || { echo "build first: cargo build --release" >&2; exit 1; }
sudo install -d -m 755 /etc/chud-engine
if [ ! -f /etc/chud-engine/engine.toml ]; then
    sudo install -m 640 -g "$(id -gn)" "$here/deploy/engine.example.toml" /etc/chud-engine/engine.toml
    echo "wrote /etc/chud-engine/engine.toml: set the key ID in it"
fi
sudo install -m 644 "$here/deploy/chud-engine.service" /etc/systemd/system/chud-engine.service
sudo systemctl daemon-reload
echo "installed. Start with: sudo systemctl start chud-engine; logs: journalctl -u chud-engine -f"
