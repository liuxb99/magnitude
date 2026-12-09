"""Portable ABI/unit checks; exercises a fake API, not native Windows counters."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from magnitude_rig.host import probes


class FakeGetPerformanceInfo:
    def __init__(self, page_size, commit_total, commit_limit, success=True):
        self.values = (page_size, commit_total, commit_limit)
        self.success = success

    def __call__(self, ptr, size):
        info = ctypes.cast(ptr, ctypes.POINTER(probes._PerformanceInformation)).contents
        assert size == info.size == ctypes.sizeof(probes._PerformanceInformation)
        info.page_size, info.commit_total, info.commit_limit = self.values
        return self.success


def fake_api(*args, **kwargs):
    return patch.object(probes.c, "windll", SimpleNamespace(
        psapi=SimpleNamespace(GetPerformanceInfo=FakeGetPerformanceInfo(*args, **kwargs))
    ), create=True)


class WindowsCommitProbeTest(unittest.TestCase):
    def test_scales_pages_to_bytes_using_native_size(self):
        with fake_api(8192, 10, 20):
            self.assertEqual(probes.windows_commit_memory(), {"used": 81920, "total": 163840})

    def test_failed_or_incoherent_win32_data_is_not_reported_as_zero(self):
        for page, used, limit in ((0, 1, 2), (4096, 1, 0), (4096, 3, 2)):
            with fake_api(page, used, limit), self.assertRaises(ValueError):
                probes.windows_commit_memory()
        with fake_api(4096, 0, 0, success=False), self.assertRaises(OSError):
            probes.windows_commit_memory()

    def test_physical_and_commit_stay_independent(self):
        status = probes.MemoryStatus(total_physical=100, available_physical=25)
        with (
            patch.object(probes, "_add_nvidia"),
            patch.object(probes, "_windows_ticks", return_value=(0, 1)),
            patch.object(probes, "windows_memory_status", return_value=status),
            fake_api(4096, 8, 16),
        ):
            reading = probes.WindowsProbe().read().to_json()
        self.assertEqual(reading["memory_bytes"]["system"], {"used": 75, "total": 100})
        self.assertEqual(reading["memory_bytes"]["system_commit"], {"used": 32768, "total": 65536})

    def test_missing_commit_does_not_erase_physical_data(self):
        status = probes.MemoryStatus(total_physical=100, available_physical=25)
        with (
            patch.object(probes, "_add_nvidia"),
            patch.object(probes, "_windows_ticks", return_value=(0, 1)),
            patch.object(probes, "windows_memory_status", return_value=status),
            fake_api(4096, 0, 0, success=False),
        ):
            reading = probes.WindowsProbe().read().to_json()
        self.assertEqual(reading["memory_bytes"], {"system": {"used": 75, "total": 100}})
        self.assertIn("memory:system_commit", reading["errors"])


    def test_missing_physical_data_does_not_erase_commit_data(self):
        with (
            patch.object(probes, "_add_nvidia"),
            patch.object(probes, "_windows_ticks", return_value=(0, 1)),
            patch.object(probes, "windows_memory_status", side_effect=OSError("unavailable")),
            fake_api(4096, 8, 16),
        ):
            reading = probes.WindowsProbe().read().to_json()
        self.assertEqual(reading["memory_bytes"], {"system_commit": {"used": 32768, "total": 65536}})
        self.assertIn("memory:system", reading["errors"])


if __name__ == "__main__":
    unittest.main()
