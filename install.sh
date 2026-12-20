#!/usr/bin/env bash
# FocusGuard one-command installer for Linux and macOS.
# Copyright (c) 2026 Alvis Emerin Jobi - MIT License.
#
# It installs system libraries (Linux only), the `uv` tool, a private Python 3.12 and all packages
# into ./.venv, so it never touches your system Python and works even if your Python is too new (3.13+).
set -u
cd "$(dirname "$0")" || exit 1
say()  { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[error] %s\033[0m\n' "$*"; exit 1; }

echo "FocusGuard installer - Copyright (c) 2026 Alvis Emerin Jobi (MIT License)"
OS="$(uname -s)"; ARCH="$(uname -m)"

# ---------------------------------------------------------------- 1. system libraries (Linux)
install_pkgs() {            # $1 = install command prefix, rest = packages (each tried separately)
  local cmd="$1"; shift
  for p in "$@"; do $cmd "$p" >/dev/null 2>&1 || warn "optional package not installed: $p"; done
}
if [ "$OS" = "Linux" ]; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then
    command -v sudo >/dev/null 2>&1 && SUDO="sudo" || warn "sudo not found: skipping system libraries (run as root if the app fails to start)"
  fi
  say "Installing system libraries (you may be asked for your password)"
  if command -v apt-get >/dev/null 2>&1; then               # Debian, Ubuntu, Mint, Pop!_OS, Zorin, Kali, Raspberry Pi OS...
    $SUDO apt-get update -y >/dev/null 2>&1
    install_pkgs "$SUDO apt-get install -y" curl ca-certificates libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
      libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
      libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libdbus-1-3 libfontconfig1 libasound2
  elif command -v dnf >/dev/null 2>&1 || command -v yum >/dev/null 2>&1; then   # Fedora, RHEL, Rocky, Alma, CentOS Stream
    PM="$(command -v dnf || command -v yum)"
    install_pkgs "$SUDO $PM install -y" curl ca-certificates mesa-libGL mesa-libEGL glib2 libSM libXext libXrender \
      libxkbcommon-x11 xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util-wm dbus-libs fontconfig alsa-lib
  elif command -v pacman >/dev/null 2>&1; then              # Arch, Manjaro, EndeavourOS, Garuda
    $SUDO pacman -Sy --noconfirm >/dev/null 2>&1
    install_pkgs "$SUDO pacman -S --needed --noconfirm" curl ca-certificates mesa glib2 libsm libxext libxrender \
      libxkbcommon-x11 xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util-wm dbus fontconfig alsa-lib
  elif command -v zypper >/dev/null 2>&1; then              # openSUSE Leap / Tumbleweed, SLE
    install_pkgs "$SUDO zypper --non-interactive install" curl ca-certificates Mesa-libGL1 Mesa-libEGL1 libglib-2_0-0 \
      libSM6 libXext6 libXrender1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
      libxcb-render-util0 libdbus-1-3 fontconfig libasound2
  elif command -v apk >/dev/null 2>&1; then
    die "Alpine Linux (musl) has no MediaPipe wheels. Use a glibc distro, or run FocusGuard inside a Debian/Ubuntu container (distrobox). See INSTALL.md."
  elif command -v nix-env >/dev/null 2>&1 && [ -e /etc/NIXOS ]; then
    die "NixOS: use 'nix-shell -p uv' (or distrobox) and then run this script. See INSTALL.md."
  else
    warn "Unknown package manager. If the app does not start, install the Qt xcb libraries (see INSTALL.md)."
  fi
  case "$ARCH" in x86_64|amd64|aarch64|arm64) ;; *) warn "CPU architecture $ARCH may not have MediaPipe wheels.";; esac
elif [ "$OS" = "Darwin" ]; then
  say "macOS detected (no system libraries needed)"
else
  die "Unsupported system: $OS. On Windows use install.bat."
fi

# ---------------------------------------------------------------- 2. uv (fast installer that also fetches Python 3.12)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (Python package manager)"
  if command -v curl >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then wget -qO- https://astral.sh/uv/install.sh | sh
  else die "Need curl or wget to download uv. Install one and run this script again."; fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv was not installed. See INSTALL.md for the manual method."

# ---------------------------------------------------------------- 3. private Python 3.12 + packages
say "Creating a private Python 3.12 environment in ./.venv"
uv venv --python 3.12 --allow-existing .venv || die "Could not create the Python 3.12 environment (check your internet connection)."
say "Installing FocusGuard packages (about 400 MB, one time)"
uv pip install --python .venv/bin/python -r requirements.txt || die "Package installation failed. Re-run ./install.sh (network hiccup?)."

# ---------------------------------------------------------------- 4. verify + launcher
chmod +x run.sh install.sh 2>/dev/null
say "Checking the installation"
.venv/bin/python main.py --check || warn "Check reported a problem. See INSTALL.md > Troubleshooting."

if [ "$OS" = "Linux" ]; then                                # app-menu entry
  APPDIR="$HOME/.local/share/applications"; mkdir -p "$APPDIR"
  cat > "$APPDIR/focusguard.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=FocusGuard
Comment=AI focus and posture monitor - by Alvis Emerin Jobi
Exec=$(pwd)/run.sh
Path=$(pwd)
Terminal=false
Categories=Utility;
DESK
  id -nG 2>/dev/null | grep -qw video || warn "You are not in the 'video' group. If the camera fails: sudo usermod -aG video \$USER   (then log out and in)"
fi
[ "$OS" = "Darwin" ] && echo "macOS: allow Camera (and Screen Recording) for Terminal when asked: System Settings > Privacy & Security."

say "Done!  Start FocusGuard with:   ./run.sh"
