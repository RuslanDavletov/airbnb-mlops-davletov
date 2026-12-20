import pickle
import numpy as np

from src.train import NUMERIC


def test_preprocessing(trained_pipeline, split_samples):
    X_train, _, X_test, _, _, _ = split_samples

    preprocessor = trained_pipeline.named_steps["preprocessor"]

    imputer = preprocessor.named_transformers_["num"]
    statistics_before = imputer.statistics_.copy()

    train_prepared = preprocessor.transform(X_train)
    test_prepared = preprocessor.transform(X_test)

    if hasattr(train_prepared, "toarray"):
        train_prepared = train_prepared.toarray()

    if hasattr(test_prepared, "toarray"):
        test_prepared = test_prepared.toarray()

    assert train_prepared.shape[0] == len(X_train)
    assert test_prepared.shape[0] == len(X_test)
    assert train_prepared.shape[1] == test_prepared.shape[1]

    assert np.isfinite(train_prepared).all()
    assert np.isfinite(test_prepared).all()

    bathroom_index = NUMERIC.index("bathrooms")

    assert train_prepared[3, bathroom_index] == 1

    np.testing.assert_allclose(
        imputer.statistics_,
        statistics_before
    )

    encoder = (
        preprocessor.named_transformers_["cat"]
        .named_steps["encode"]
    )

    assert "Greenwich" not in encoder.categories_[0]

    start = len(NUMERIC)
    end = start + len(encoder.categories_[0])

    assert (test_prepared[0, start:end] == 0).all()


def test_predictions(trained_pipeline, split_samples):
    _, _, X_test, _, _, _ = split_samples

    predictions = trained_pipeline.predict(X_test)

    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_batch_matches_single(trained_pipeline, split_samples):
    _, _, X_test, _, _, _ = split_samples

    batch_predictions = trained_pipeline.predict(X_test)

    single_predictions = [
        trained_pipeline.predict(X_test.iloc[[i]])[0]
        for i in range(len(X_test))
    ]

    np.testing.assert_allclose(
        batch_predictions,
        single_predictions
    )


def test_serialization(
    trained_pipeline,
    split_samples,
    tmp_path
):
    _, _, X_test, _, _, _ = split_samples

    before = trained_pipeline.predict(X_test)

    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    assert path.is_file()

    with path.open("rb") as file:
        restored = pickle.load(file)

    after = restored.predict(X_test)

    np.testing.assert_allclose(
        before,
        after,
        rtol=1e-10,
        atol=1e-10
    )