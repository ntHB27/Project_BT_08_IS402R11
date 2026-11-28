#!/bin/bash
# Copy the shared preprocessing module into the function package before deploying.
# (The Function App only uploads this folder, so it cannot import ../data/preprocess_data.py.)
set -e
cd "$(dirname "$0")"
cp ../data/preprocess_data.py ./preprocess_data.py
echo "Copied data/preprocess_data.py -> etl_function/preprocess_data.py. Ready to deploy this folder."
