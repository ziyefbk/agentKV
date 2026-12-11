# SPDX-License-Identifier: Apache-2.0
"""Install after the native scheduler finishes importing in worker processes."""
import importlib.abc
import importlib.machinery
import os
import sys

class SchedulerHook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'sglang.srt.managers.scheduler':
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module
        def load(module):
            execute(module)
            from agentkv.sglang_plugin import install
            install()
        spec.loader.exec_module = load
        return spec

if os.getenv('AGENTKV_ENABLED') == '1':
    sys.meta_path.insert(0, SchedulerHook())
