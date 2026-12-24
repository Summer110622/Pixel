"""Target the five surviving follow-up mutations and the new migration guards."""
import mutation_check as harness

harness.T = "tests/test_audit_followup.py::"
harness.CASES = [
    ("R3", "pixel/configuration_pixel.py",
     "if isinstance(value, bool) or not isinstance(value, Integral):",
     "if isinstance(value, bool):", "test_config_rejects_nonintegral_dimensions"),
    ("R10", "pixel/evaluation.py", "    model.eval()\n", "    pass\n",
     "test_score_dropout_uses_eval_and_restores_mixed_modes"),
    ("R12", "pixel/evaluation.py", '        if not math.isfinite(nll):\n            raise ValueError("Nonfinite byte NLL")',
     "        pass", "test_score_nonfinite_rejected_and_mode_restored"),
    ("R13", "pixel/trainer.py", 'if self.args.world_size != 1 or getattr(self.model, "hf_device_map", None):',
     "if False:", "test_evaluate_rejects_unsupported_placement"),
    ("R14", "pixel/trainer.py", "dataset = self.eval_dataset if eval_dataset is None else eval_dataset",
     "dataset = self.eval_dataset", "test_eval_override_uses_other_dataset"),
    ("Q1-warning", "pixel/data.py", "        if isinstance(source, str):\n",
     "        if False:\n", "test_implicit_string_warns_and_never_reads"),
    ("Q1-explicit-text", "pixel/data.py", "return cls(io.StringIO(text), **kwargs)",
     "return cls(text, **kwargs)", "test_explicit_text_no_file_probe_or_warning"),
    ("Q3-generation", "pixel/modeling_pixel.py",
     "if any(isinstance(value, bool) or not isinstance(value, Integral)\n               for value in (max_new_pixels, top_k)):",
     "if any(isinstance(value, bool) for value in (max_new_pixels, top_k)):",
     "test_generation_rejects_nonintegral_counts"),
    ("Q3-boolean-config", "pixel/configuration_pixel.py",
     "if isinstance(value, bool) or not isinstance(value, Integral):",
     "if not isinstance(value, Integral):", "test_python_bool_dimensions"),
    ("Q3-eps", "pixel/configuration_pixel.py",
     'finite_real(layer_norm_eps, "layer_norm_eps", torch.finfo(torch.float32).tiny)',
     'finite_real(layer_norm_eps, "layer_norm_eps", 0.0)', "test_config_eps_representable"),
    ("Q3-initializer", "pixel/configuration_pixel.py",
     'initializer_range = finite_real(initializer_range, "initializer_range", 0.0)',
     "initializer_range = float(initializer_range)", "test_config_initializer_range"),
    ("Q3-index", "pixel/legacy.py", "UnicodeError, RecursionError)", "UnicodeError)",
     "test_index_parser_recursion_error_normalized"),
]

if __name__ == "__main__":
    harness.main()
