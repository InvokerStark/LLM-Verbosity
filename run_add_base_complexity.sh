cd /workspace/verl

PARQUET_PATHS=(
    "/data/dataset/humanevalplus/humanevalplus-python.parquet"
    "/data/dataset/humanevalplus/humanevalplus-cr-python.parquet"
    "/data/dataset/mbppplus-format/mbppplus-format-python.parquet"
    "/data/dataset/mbppplus-format/mbppplus-format-cr-python.parquet"
)

FALLBACK_PREFIX="/data/dataset"

for p in "${PARQUET_PATHS[@]}"; do
    if [ -f "$p" ]; then
        echo "Processing $p"
        python /workspace/verl/evaluation/add_base_complexity_to_parquet.py "$p"
    else
        fallback="${p/\/mnt\/oss-write\/users\//\/mnt\/group\/users\/}"
        if [ -f "$fallback" ]; then
            echo "Processing fallback $fallback"
            python /workspace/verl/evaluation/add_base_complexity_to_parquet.py "$fallback"
        else
            echo "ERROR: $p not found (also tried $fallback)"
        fi
    fi
done

echo "Done."
