"""Add base_cyclomatic_complexity / base_source_lines_of_code / base_cognitive_complexity
columns to parquet files by computing from canonical_solution.

Usage:
    python add_base_complexity_to_parquet.py /path/to/file.parquet
"""
import sys
import ast
import json
import textwrap
import pandas as pd
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
from cognitive_complexity.api import get_cognitive_complexity


def compute_base_complexity(code):
    try:
        cc_results = cc_visit(code)
        if cc_results:
            avg_cc = round(sum(b.complexity for b in cc_results) / len(cc_results), 2)
        else:
            avg_cc = 1.0
        sloc = raw_analyze(code).sloc
        tree = ast.parse(code)
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if funcs:
            cog = sum(get_cognitive_complexity(f) for f in funcs)
        else:
            indented = textwrap.indent(code, "    ")
            wrapped = ast.parse(f"def _main():\n{indented}")
            cog = get_cognitive_complexity(wrapped.body[0])
        return avg_cc, sloc, cog
    except Exception as e:
        print(f"  WARNING: complexity computation failed: {e}")
        return 1.0, 1, 0


def main():
    path = sys.argv[1]
    df = pd.read_parquet(path)
    print(f"Loaded {path}: {len(df)} rows, columns={list(df.columns)}")

    cols_exist = all(c in df.columns for c in [
        "base_cyclomatic_complexity", "base_source_lines_of_code", "base_cognitive_complexity"
    ])
    if cols_exist:
        n_null = df["base_cyclomatic_complexity"].isnull().sum()
        if n_null == 0:
            print(f"  All base complexity columns already present and non-null. Skipping.")
            return
        print(f"  Columns exist but {n_null} rows have null values. Recomputing...")

    cc_vals, sloc_vals, cog_vals = [], [], []
    for _, row in df.iterrows():
        extra = json.loads(row["extra_info"]) if isinstance(row["extra_info"], str) else row["extra_info"]
        prompt = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]

        canonical = extra.get("canonical_solution", "")
        original_prompt = extra.get("original_prompt", "")
        full_code = original_prompt + canonical

        cc, sloc, cog = compute_base_complexity(full_code)
        cc_vals.append(float(cc))
        sloc_vals.append(float(sloc))
        cog_vals.append(float(cog))

    df["base_cyclomatic_complexity"] = cc_vals
    df["base_source_lines_of_code"] = sloc_vals
    df["base_cognitive_complexity"] = cog_vals

    df.to_parquet(path, index=False)
    print(f"Saved {path} with base complexity columns")
    print(f"  CC:   min={min(cc_vals)}, max={max(cc_vals)}, mean={sum(cc_vals)/len(cc_vals):.2f}")
    print(f"  SLOC: min={min(sloc_vals)}, max={max(sloc_vals)}, mean={sum(sloc_vals)/len(sloc_vals):.2f}")
    print(f"  CoG:  min={min(cog_vals)}, max={max(cog_vals)}, mean={sum(cog_vals)/len(cog_vals):.2f}")


if __name__ == "__main__":
    main()
