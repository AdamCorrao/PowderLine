#!/usr/bin/env bash
set -euo pipefail
javac --release 21 -encoding UTF-8 -d classes src/org/powderline/maud/MemoryPreferencesFactory.java
mkdir -p "$PREFIX/share/powderline"
# A fixed entry date keeps the jar's bytes independent of the build time.
jar --create --date=2026-01-01T00:00:00Z --file "$PREFIX/share/powderline/powderline-maud-preferences.jar" -C classes .
