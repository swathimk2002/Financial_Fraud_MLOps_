import pandas as pd

from src.preprocessing.preprocessor import build_preprocessor


def create_sample_features():
    """Create sample pre-transaction features."""
    return pd.DataFrame({
        "step": [1, 2, 3],
        "amount": [100.0, 200.0, 300.0],
        "oldbalanceOrg": [500.0, 600.0, 700.0],
        "oldbalanceDest": [1000.0, 1100.0, 1200.0],
        "amount_to_orig_balance_ratio": [0.2, 0.3, 0.4],
        "amount_to_dest_balance_ratio": [0.1, 0.2, 0.3],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
    })


def test_preprocessor_fits_and_transforms_features():
    """Verify preprocessing produces a numerical feature matrix."""
    df = create_sample_features()

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df)

    assert transformed.shape[0] == len(df)
    assert transformed.shape[1] == 9
    assert not pd.isna(transformed).any()


def test_preprocessor_scales_numeric_features():
    """Verify numeric features are standardized."""
    df = create_sample_features()

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df)

    numeric_features = transformed[:, :6]

    assert abs(numeric_features.mean(axis=0)).max() < 1e-10


def test_preprocessor_handles_unknown_transaction_type():
    """Verify unseen transaction types do not cause errors."""
    train_df = create_sample_features()
    test_df = create_sample_features()
    test_df.loc[0, "type"] = "NEW_TRANSACTION_TYPE"

    preprocessor = build_preprocessor()
    preprocessor.fit(train_df)

    transformed = preprocessor.transform(test_df)

    assert transformed.shape[0] == len(test_df)
