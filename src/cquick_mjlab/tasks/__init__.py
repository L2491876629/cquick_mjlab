"""任务包注册入口（mjlab 的 `mjlab.tasks` entry point 指向这里）。

`import_packages` 会递归 import 本包下所有子包 ⇒ 只要 `config/k1/__init__.py`
里有 `register_mjlab_task(...)`，任务就会在 import 时进注册表。
"""

from mjlab.utils.lab_api.tasks.importer import import_packages

import_packages(__name__, [])
