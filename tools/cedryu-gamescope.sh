#!/usr/bin/env bash
# Deprecated alias kept for backward compatibility; use cedryu-run instead.
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cedryu-run" "$@"
