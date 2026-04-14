import os
import unittest
from unittest.mock import patch

from tinygrad.codegen.opt.heuristic import _amd_dualmv_policy
from tinygrad.helpers import getenv


class TestAmdDualmvHeuristic(unittest.TestCase):
  def tearDown(self) -> None:
    getenv.cache_clear()

  def test_exact_shape_is_default_enabled(self):
    policy = _amd_dualmv_policy({"family_int": (48, 128, 5120)})
    self.assertTrue(policy["enabled"])
    self.assertEqual(policy["group"], 32)
    self.assertEqual(policy["local"], 8)
    self.assertEqual(policy["max_threads"], 256)
    self.assertEqual(policy["small_upcast"], 2)
    self.assertEqual(policy["large_upcast"], 4)
    self.assertTrue(policy["shape_default"])

  def test_exact_shape_can_disable_default(self):
    with patch.dict(os.environ, {"AMD_DUALMV_EXACT_48_128_5120_DISABLE": "1"}, clear=False):
      getenv.cache_clear()
      self.assertFalse(_amd_dualmv_policy({"family_int": (48, 128, 5120)})["enabled"])

  def test_exact_shape_supports_exact_upcast_overrides(self):
    with patch.dict(os.environ, {"AMD_DUALMV_EXACT_48_128_5120_SMALL_UPCAST": "3", "AMD_DUALMV_EXACT_48_128_5120_LARGE_UPCAST": "8"}, clear=False):
      getenv.cache_clear()
      policy = _amd_dualmv_policy({"family_int": (48, 128, 5120)})
      self.assertEqual(policy["small_upcast"], 3)
      self.assertEqual(policy["large_upcast"], 8)

  def test_generic_upcast_overrides_beat_shape_default(self):
    with patch.dict(os.environ, {"AMD_DUALMV_SMALL_UPCAST": "6", "AMD_DUALMV_LARGE_UPCAST": "2"}, clear=False):
      getenv.cache_clear()
      policy = _amd_dualmv_policy({"family_int": (48, 128, 5120)})
      self.assertEqual(policy["small_upcast"], 6)
      self.assertEqual(policy["large_upcast"], 2)

  def test_requested_env_enables_non_exact_shape(self):
    with patch.dict(os.environ, {"AMD_DUALMV": "1", "AMD_DUALMV_LOCAL": "16", "AMD_DUALMV_MAX_THREADS": "512"}, clear=False):
      getenv.cache_clear()
      policy = _amd_dualmv_policy({"family_int": (96, 128, 4096)})
      self.assertTrue(policy["enabled"])
      self.assertEqual(policy["group"], 32)
      self.assertEqual(policy["local"], 16)
      self.assertEqual(policy["max_threads"], 512)
      self.assertFalse(policy["shape_default"])

  def test_non_exact_shape_stays_disabled_without_env(self):
    self.assertEqual(_amd_dualmv_policy({"family_int": (96, 128, 4096)}), {"enabled": False})


if __name__ == "__main__":
  unittest.main()
