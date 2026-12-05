#!/bin/bash
set -e

# Make sure we add common Homebrew paths to path just in case
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

echo "================================================================="
echo "  Homebrew, yt-dlp, and qBittorrent Automated Installer"
echo "================================================================="

# 1. Check/Install Homebrew
if ! command -v brew &> /dev/null && [ ! -f "/opt/homebrew/bin/brew" ]; then
    echo "  [1/4] Installing Homebrew (Non-Interactive)..."
    export NONINTERACTIVE=1
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    
    # Configure path environment
    echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> /Users/avanek/.zprofile
    eval "$(/opt/homebrew/bin/brew shellenv)"
else
    echo "  [✓] Homebrew is already installed."
    if [ -f "/opt/homebrew/bin/brew" ] && ! command -v brew &> /dev/null; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
fi

# 2. Install yt-dlp
echo "  [2/4] Installing yt-dlp via Homebrew..."
brew install yt-dlp

# 3. Install qBittorrent
echo "  [3/4] Installing qBittorrent via Homebrew Cask..."
brew install --cask qbittorrent

# 4. Download Video
echo "  [4/4] Downloading YouTube video to Downloads folder..."
# Download single video, skip playlists to avoid downloading the entire radio list
yt-dlp --no-playlist -P "/Users/avanek/Downloads" "https://www.youtube.com/watch?v=QEixwjq9MK4"

echo "================================================================="
echo "  [✓] Installation and download completed successfully!"
echo "  - qBittorrent is in your Applications folder."
echo "  - Video is saved in your Downloads folder."
echo "================================================================="
