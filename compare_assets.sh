#!/bin/bash
# Compare model.xml files between two robocasa installations
DIR_GOOD="/mnt/rynnbot_hangzhou/wangzixuan/robosuite/robocasa/robocasa/models/assets/objects"
DIR_BAD="/data/oss_bucket_2/wangzixuan/robocasa/robocasa/models/assets/objects"
OUTPUT="/data/oss_bucket_2/wangzixuan/robosuite/compare_result.txt"

echo "=== Comparing model.xml files ===" > "$OUTPUT"

# Check for empty files in BAD dir
echo "" >> "$OUTPUT"
echo "=== Empty model.xml in BAD dir ===" >> "$OUTPUT"
find "$DIR_BAD" -name "model.xml" -size 0 >> "$OUTPUT" 2>/dev/null

echo "" >> "$OUTPUT"
echo "=== model.xml in BAD dir but NOT in GOOD dir ===" >> "$OUTPUT"
cd "$DIR_BAD"
find . -name "model.xml" | while read f; do
    if [ ! -f "$DIR_GOOD/$f" ]; then
        echo "ONLY IN BAD: $f (size: $(stat -c%s "$DIR_BAD/$f" 2>/dev/null))" >> "$OUTPUT"
    fi
done

echo "" >> "$OUTPUT"
echo "=== model.xml in GOOD dir but NOT in BAD dir ===" >> "$OUTPUT"
cd "$DIR_GOOD"
find . -name "model.xml" | while read f; do
    if [ ! -f "$DIR_BAD/$f" ]; then
        echo "ONLY IN GOOD: $f" >> "$OUTPUT"
    fi
done

echo "" >> "$OUTPUT"
echo "=== model.xml with different sizes ===" >> "$OUTPUT"
cd "$DIR_BAD"
find . -name "model.xml" | while read f; do
    if [ -f "$DIR_GOOD/$f" ]; then
        sz_bad=$(stat -c%s "$DIR_BAD/$f" 2>/dev/null)
        sz_good=$(stat -c%s "$DIR_GOOD/$f" 2>/dev/null)
        if [ "$sz_bad" != "$sz_good" ]; then
            echo "DIFF SIZE: $f  BAD=$sz_bad  GOOD=$sz_good" >> "$OUTPUT"
        fi
    fi
done

echo "" >> "$OUTPUT"
echo "=== Total model.xml count ===" >> "$OUTPUT"
echo "GOOD dir: $(find "$DIR_GOOD" -name "model.xml" | wc -l)" >> "$OUTPUT"
echo "BAD dir: $(find "$DIR_BAD" -name "model.xml" | wc -l)" >> "$OUTPUT"

echo "Done. Results in $OUTPUT"
