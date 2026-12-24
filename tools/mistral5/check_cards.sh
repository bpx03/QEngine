#!/bin/bash
# Does Mistral 5 Nano work on this machine's cards, and how fast? One run, a table at the end: tools/mistral5/check_cards.sh --model DIR [--devices 0,1,2,3] [--quick]; --help for the rest
exec "${PYTHON:-python3}" "$(dirname "${BASH_SOURCE[0]}")/check_cards.py" "$@"
