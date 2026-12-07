"""Device-selection regression tests; no CUDA initialization or GPU is needed.

The CUDA API is mocked: these tests validate selection and argument handling,
not execution of the MX model on real GPU hardware.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

import run_train


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_CUDA_resolves_current_index_before_set_device(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device", return_value=2) as current,
              patch.object(torch.cuda, "set_device") as select):
            device = run_train.resolve_device("auto")
        self.assertEqual(device, torch.device("cuda:2"))
        current.assert_called_once_with()
        select.assert_called_once_with(torch.device("cuda:2"))

    def test_bare_CUDA_resolves_current_index_before_set_device(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device", return_value=1) as current,
              patch.object(torch.cuda, "set_device") as select):
            device = run_train.resolve_device("cuda")
        self.assertEqual(device, torch.device("cuda:1"))
        current.assert_called_once_with()
        select.assert_called_once_with(torch.device("cuda:1"))

    def test_explicit_CUDA_index_is_preserved(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device") as current,
              patch.object(torch.cuda, "set_device") as select):
            device = run_train.resolve_device("cuda:3")
        self.assertEqual(device, torch.device("cuda:3"))
        current.assert_not_called()
        select.assert_called_once_with(torch.device("cuda:3"))

    def test_auto_selects_CPU_when_CUDA_is_unavailable(self):
        with (patch.object(torch.cuda, "is_available", return_value=False),
              patch.object(torch.cuda, "current_device") as current,
              patch.object(torch.cuda, "set_device") as select):
            device = run_train.resolve_device("auto")
        self.assertEqual(device, torch.device("cpu"))
        current.assert_not_called()
        select.assert_not_called()

    def test_explicit_CPU_is_preserved_even_if_CUDA_is_available(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device") as current,
              patch.object(torch.cuda, "set_device") as select):
            device = run_train.resolve_device("cpu")
        self.assertEqual(device, torch.device("cpu"))
        current.assert_not_called()
        select.assert_not_called()

    def test_explicit_CUDA_unavailable_raises_without_selecting_a_device(self):
        for requested in ("cuda", "cuda:0"):
            with (self.subTest(requested=requested),
                  patch.object(torch.cuda, "is_available", return_value=False),
                  patch.object(torch.cuda, "current_device") as current,
                  patch.object(torch.cuda, "set_device") as select):
                with self.assertRaisesRegex(RuntimeError, "CUDA is niet beschikbaar"):
                    run_train.resolve_device(requested)
                current.assert_not_called()
                select.assert_not_called()

    def test_unsupported_device_type_is_rejected(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device") as current,
              patch.object(torch.cuda, "set_device") as select):
            with self.assertRaisesRegex(ValueError, "CPU en CUDA"):
                run_train.resolve_device("mps")
        current.assert_not_called()
        select.assert_not_called()


if __name__ == "__main__":
    unittest.main()
