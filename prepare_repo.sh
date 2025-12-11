#!/bin/bash
set -e
SRC_DIR="streamlit_model"
OUT="streamlit_model_for_git.zip"
zip -r $OUT $SRC_DIR -x "$SRC_DIR/model/*" "$SRC_DIR/tokenizer/*"
echo "Created zip archive: $OUT"
