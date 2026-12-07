#!/bin/bash

total=0
for f in "$@"; do
    count=$(grep -c "</event>" "$f")
    echo "$count  $f"
    total=$((total + count))
done
echo "---"
echo "$total  TOTAL"
