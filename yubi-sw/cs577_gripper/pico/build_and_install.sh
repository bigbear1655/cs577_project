#!/usr/bin/env bash
# Build the tracked Unity scene and install it on the ADB-selected headset.
set -euo pipefail
project_dir=$(cd "$(dirname "$0")" && pwd)
unity_editor=${UNITY_EDITOR:-"$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity"}
if [[ ! -x "$unity_editor" ]]; then
    echo "Set UNITY_EDITOR to the installed Unity 2022.3.62f3 Editor executable." >&2
    exit 1
fi
adb get-state
mkdir -p "$project_dir/Builds"
build_log="$project_dir/Builds/build.log"
echo "Unity build log: $build_log"
if ! "$unity_editor" -batchmode -nographics -quit -buildTarget Android \
    -projectPath "$project_dir" -executeMethod PicoAndroidBuild.Build \
    -logFile "$build_log"; then
    if [[ -f "$build_log" ]]; then
        tail -n 12 "$build_log" >&2
    fi
    exit 1
fi
adb install -r "$project_dir/Builds/CS577Tracker.apk"
adb shell am start -W -n org.cs577.grippertracker/com.unity3d.player.UnityPlayerActivity
