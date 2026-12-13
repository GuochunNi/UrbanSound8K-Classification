"""Compare live classifications to the three stored fold 10 runs."""
import numpy as np
import pandas as pd
from engine import Engine, decode, project_path


def verify():
    root = project_path()
    engine = Engine(root)
    if len(engine.paths) != 837:
        raise FileNotFoundError("Set URBANSOUND8K_DIR to the folder containing metadata and audio/fold10.")
    tables = [pd.read_csv(root / path).set_index("slice_file_name") for path in
              ("SVM/results/test_predictions.csv", "evaluation/predictions.csv",
               "Improved_CNN/results/test_predictions.csv")]
    for path in engine.paths:
        raw, rate = decode(path.read_bytes())
        x = engine.preprocess(raw, rate)
        results, spec = engine.predict(x)
        assert tuple(x.shape) == (1, 22050) and spec.shape == (64, 44)
        for result, table in zip(results, tables, strict=True):
            assert result["index"] == int(table.loc[path.name, "predicted_id"]), path.name
            if "probs" in result:
                np.testing.assert_allclose(sum(result["probs"]), 1., atol=1e-6)
    print(f"Verified {len(engine.paths)} clips and {3*len(engine.paths)} classifications.")


if __name__ == "__main__":
    verify()
