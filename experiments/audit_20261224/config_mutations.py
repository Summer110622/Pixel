"""Recheck normalization and dropout validation in isolated test copies."""
import mutation_check as harness

harness.T = "tests/test_config_serialization.py::"
harness.CASES = [
    ("N2", "pixel/configuration_pixel.py", "return int(value)", "return value",
     "test_integral_config_round_trip"),
    ("N7", "pixel/configuration_pixel.py", "value = float(value)", "value = value",
     "test_real_config_round_trip"),
    ("S2-hidden-normalization", "pixel/configuration_pixel.py",
     'hidden_dropout = finite_real(hidden_dropout, "hidden_dropout", 0.0)',
     'hidden_dropout = hidden_dropout', "test_dropout_valid_scalar_round_trip"),
    ("S2-attention-normalization", "pixel/configuration_pixel.py",
     'attention_dropout = finite_real(attention_dropout, "attention_dropout", 0.0)',
     'attention_dropout = attention_dropout', "test_dropout_valid_scalar_round_trip"),
    ("M8-hidden-upper", "pixel/configuration_pixel.py",
     "if hidden_dropout >= 1.0:", "if False:", "test_dropout_rejects_invalid_scalars"),
    ("S2-attention-upper", "pixel/configuration_pixel.py",
     "if attention_dropout >= 1.0:", "if False:", "test_dropout_rejects_invalid_scalars"),
]

if __name__ == "__main__":
    harness.main()
