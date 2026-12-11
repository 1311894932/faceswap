"""The vendored stack must import on a machine without GGUF or Prometheus.

Both are optional in this checkout: H3 reads safetensors, and a batch run has no
metrics endpoint. If either import becomes unconditional again, the whole ops
package fails to import before any model loads.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PLATFORM", "cuda")


class LeanEnvironmentTest(unittest.TestCase):
    def test_ops_import_without_gguf(self):
        import lightx2v.utils.ggml_tensor as ggml_tensor

        self.assertIsNone(ggml_tensor.gguf, "test assumes gguf is not installed")
        self.assertEqual(ggml_tensor.dequantize_functions, {})
        self.assertEqual(ggml_tensor.TORCH_COMPATIBLE_QTYPES, (None,))

        import lightx2v.common.ops  # noqa: F401  - the import that used to fail

        from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

        self.assertIn("Default", MM_WEIGHT_REGISTER)
        self.assertFalse([k for k in MM_WEIGHT_REGISTER if k.startswith("gguf")])

    def test_gguf_entry_points_fail_loudly(self):
        import lightx2v.utils.ggml_tensor as ggml_tensor

        with self.assertRaises(ImportError):
            ggml_tensor.load_gguf_sd_ckpt("/nonexistent/model.gguf")

    def test_metrics_degrade_to_noops(self):
        import lightx2v.server.metrics.metrics as metrics

        metric = metrics.Counter("test_metric", "desc", ["label"])
        self.assertIs(metric.labels("x"), metric)  # chaining still works
        self.assertIsNone(metric.observe(1.0))
        self.assertIsNone(metric.inc())

    def test_monitor_builds_without_prometheus(self):
        from lightx2v.server.metrics import monitor_cli

        self.assertIsNotNone(monitor_cli.lightx2v_run_per_step_dit_duration)


if __name__ == "__main__":
    unittest.main()
