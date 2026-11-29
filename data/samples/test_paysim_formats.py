import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tempfile
from pathlib import Path

import pandas as pd

from src.pipeline import run_data_pipeline

source = pd.read_csv(
    "data/samples/paysim_sample_200k.csv",
    nrows=1000,
)

formats = ["json", "jsonl", "parquet", "excel"]

print("PaySim test rows:", len(source))

with tempfile.TemporaryDirectory(dir="data/samples") as temp_dir:
    root = Path(temp_dir)

    for name in formats:
        extension = {
            "json": ".json",
            "jsonl": ".jsonl",
            "parquet": ".parquet",
            "excel": ".xlsx",
        }[name]

        file_path = root / f"paysim_test{extension}"

        if name == "json":
            source.to_json(file_path, orient="records")
        elif name == "jsonl":
            source.to_json(file_path, orient="records", lines=True)
        elif name == "parquet":
            source.to_parquet(file_path, index=False)
        else:
            source.to_excel(file_path, index=False)

        result = run_data_pipeline(file_path)

        print(
            name.upper(),
            "| rows:", len(result.dataframe),
            "| valid:", len(result.cleaned_dataframe),
            "| quarantined:", len(result.quarantined_dataframe),
            "| validation:", result.is_valid,
        )

        assert len(result.dataframe) == 1000
        assert len(result.cleaned_dataframe) == 1000
        assert result.is_valid

print("Temporary test files cleaned up.")

