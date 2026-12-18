"""Run 012C Forth assertions in a process with recorded ownership."""
import runpy
import unittest

from tests import fb_config


class Runtime012C(unittest.TestCase):
    def probe(self, name):
        root = fb_config.ROOT
        run = runpy.run_path(str(root / "tools/bench-pids.py"))["run_recorded"]
        rc, output = run([fb_config.GFORTH_FAST, str(root / "tests" / name)],
                         env=fb_config.default_env(), cwd=root, timeout=240,
                         pid_dir=root / "build/tmp/012c/pids", task=name)
        self.assertEqual(rc, 0, output)

    def test_handled_stack(self):
        self.probe("stack-012c.fs")

    def test_load_progress(self):
        fb_config.require_smollm2()
        self.probe("callback-012c.fs")

    def test_partial_allocations(self):
        fb_config.require_smollm2()
        self.probe("allocation-012c.fs")
        self.probe("cli-prompt-012c.fs")

    def test_request_seed(self):
        fb_config.require_smollm2()
        self.probe("seed-012c.fs")

    def test_stop_contract(self):
        self.probe("stops-012c.fs")
