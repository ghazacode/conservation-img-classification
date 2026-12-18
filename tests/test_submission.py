import numpy as np
import pandas as pd
import pytest

from conservision.calibration import TemperatureScaler
from conservision.submission import SubmissionWriter

CLASSES = ["antelope_duiker", "bird", "blank", "civet_genet", "hog", "leopard", "monkey_prosimian", "rodent"]


@pytest.fixture
def format_csv(tmp_path):
    ids = ["ZJ1", "ZJ2", "ZJ3"]
    df = pd.DataFrame(np.full((3, 8), 0.125), columns=CLASSES)
    df.insert(0, "id", ids)
    path = tmp_path / "submission_format.csv"
    df.to_csv(path, index=False)
    return path


def test_rows_are_realigned_to_the_official_order(format_csv):
    writer = SubmissionWriter(format_csv, CLASSES)
    probs = np.eye(8)[[2, 0, 1]]  # predictions arrive in a shuffled order
    out = writer.build(["ZJ3", "ZJ1", "ZJ2"], probs)
    assert out["id"].tolist() == ["ZJ1", "ZJ2", "ZJ3"]
    assert out.loc[0, "antelope_duiker"] > 0.99  # ZJ1 kept its own prediction
    assert list(out.columns) == ["id"] + CLASSES


def test_probabilities_are_valid(format_csv):
    writer = SubmissionWriter(format_csv, CLASSES)
    out = writer.build(["ZJ1", "ZJ2", "ZJ3"], np.random.default_rng(0).random((3, 8)))
    values = out[CLASSES].to_numpy()
    assert np.allclose(values.sum(axis=1), 1.0)
    assert (values > 0).all() and (values < 1).all()  # clipped away from 0/1 for log loss


def test_missing_ids_are_rejected(format_csv):
    writer = SubmissionWriter(format_csv, CLASSES)
    with pytest.raises(ValueError, match="id mismatch"):
        writer.build(["ZJ1", "ZJ2"], np.full((2, 8), 0.125))


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 8, size=500)
    logits = rng.normal(size=(500, 8))
    logits[np.arange(500), labels] += 2.0
    logits *= 5.0  # same ranking, but far too confident
    scaler = TemperatureScaler().fit(logits, labels)
    assert scaler.temperature > 1.5

    def nll(p):
        return -np.log(p[np.arange(500), labels]).mean()

    assert nll(scaler.transform(logits)) < nll(TemperatureScaler(1.0).transform(logits))
    # A single temperature never changes the predicted class.
    assert (scaler.transform(logits).argmax(1) == logits.argmax(1)).all()
