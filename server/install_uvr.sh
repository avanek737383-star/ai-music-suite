#!/bin/bash
set -e

DOWNLOAD_URL="https://github.com/Anjok07/ultimatevocalremovergui/releases/download/v5.6/Ultimate_Vocal_Remover_v5_6_MacOS_arm64.dmg"
DMG_PATH="/Users/avanek/Downloads/UVR_arm64.dmg"

echo "================================================================="
echo "  Ultimate Vocal Remover (UVR5) macOS Installer"
echo "================================================================="
echo "  1. Downloading UVR v5.6 DMG (approx. 1.8GB)..."
curl -L -o "$DMG_PATH" "$DOWNLOAD_URL"

echo "  2. Mounting DMG..."
# Mount the DMG quietly and get the mount point
MOUNT_INFO=$(hdiutil attach "$DMG_PATH" -nobrowse)
MOUNT_DIR=$(echo "$MOUNT_INFO" | grep -o '/Volumes/[^"'\''\n]*' | head -n 1)
echo "     Mounted at: $MOUNT_DIR"

echo "  3. Copying Ultimate Vocal Remover to Applications..."
# Copy the app to the root Applications directory
cp -R "$MOUNT_DIR/"*.app "/Applications/"

echo "  4. Unmounting DMG..."
hdiutil detach "$MOUNT_DIR"

echo "  5. Bypassing macOS Gatekeeper quarantine restrictions..."
# Remove quarantine flags so user can launch it immediately
xattr -rd com.apple.quarantine "/Applications/Ultimate Vocal Remover.app" || true

echo "  6. Cleaning up installer files..."
rm -f "$DMG_PATH"

echo "================================================================="
echo "  [✓] Ultimate Vocal Remover v5.6 is successfully installed!"
echo "  You can find it in your Applications folder and launch it."
echo "================================================================="
