#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HLSL_DIR="$ROOT_DIR/shaders/hlsl"
DXIL_DIR="$ROOT_DIR/shaders/compiled/dxil"
WIN_TMP="/mnt/c/Users/Public/gpusc_dxc_tmp"
WIN_TMP_W='C:\Users\Public\gpusc_dxc_tmp'
DXC="/mnt/c/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe"

mkdir -p "$DXIL_DIR" "$WIN_TMP"
trap 'rm -rf "$WIN_TMP"' EXIT

for src in "$HLSL_DIR"/*.hlsl; do
    base="$(basename "$src" .hlsl)"
    case "$base" in
        cs_*) profile="cs_6_0" ;;
        vs_*) profile="vs_6_0" ;;
        ps_*) profile="ps_6_0" ;;
        *)    echo "Unknown shader prefix: $base" >&2; exit 1 ;;
    esac

    cp "$src" "$WIN_TMP/${base}.hlsl"

    "$DXC" -T "$profile" -E main -O3 \
        -Fo "${WIN_TMP_W}\\${base}.dxil" \
        "${WIN_TMP_W}\\${base}.hlsl" < /dev/null >/dev/null

    cp "$WIN_TMP/${base}.dxil" "$DXIL_DIR/${base}.dxil"
    echo "[dxc] Built ${base}.dxil ($(wc -c < "$DXIL_DIR/${base}.dxil") B)"
done
