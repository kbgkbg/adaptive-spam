#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -f Generated/Metadata.json && test -d Generated/AdaptiveCNN.mlpackage || {
    echo "Generate model files first: python -m lab.export" >&2
    exit 1
}
xcodegen generate
xcodebuild -project AdaptiveSpam.xcodeproj -scheme AdaptiveSpam -configuration Debug \
  -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
