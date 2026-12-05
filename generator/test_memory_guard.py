import os
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch

from memory_guard import GIB, memory_limit_bytes, physical_bytes, run_guarded


class MemoryGuardTests(unittest.TestCase):
    def test_budget_reserves_six_gib_on_this_mac(self):
        with patch('memory_guard.psutil.virtual_memory') as vm:
            vm.return_value.total = 16 * GIB
            self.assertEqual(memory_limit_bytes(), 10 * GIB)

    def test_native_footprint_includes_touched_allocation(self):
        before = physical_bytes(os.getpid())
        block = bytearray(32 * 1024 ** 2)
        self.assertGreater(physical_bytes(os.getpid()), before + 16 * 1024 ** 2)
        del block

    def test_watchdog_terminates_memory_hungry_child(self):
        result = run_guarded([
            sys.executable, '-c',
            'import time; x = bytearray(128 * 1024 ** 2); time.sleep(20)'
        ], limit=64 * 1024 ** 2, reserve=0)
        self.assertEqual(result, 75)

    def test_normal_exit_preserved(self):
        self.assertEqual(run_guarded([sys.executable, '-c', 'pass'], reserve=0), 0)

    def test_ctrl_c_reaps_server(self):
        script = (
            'import sys; from memory_guard import run_guarded; '
            'sys.exit(run_guarded([sys.executable, "-c", "import time; time.sleep(30)"], reserve=0))'
        )
        parent = subprocess.Popen([sys.executable, '-u', '-c', script], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        try:
            import psutil
            import time
            deadline = time.monotonic() + 5
            children = []
            while time.monotonic() < deadline:
                children = psutil.Process(parent.pid).children()
                if children:
                    break
                time.sleep(.05)
            self.assertTrue(children)
            parent.send_signal(signal.SIGINT)
            parent.communicate(timeout=8)
            self.assertFalse(any(child.is_running() for child in children))
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.communicate()


if __name__ == '__main__':
    unittest.main()
