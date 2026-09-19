import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("VLABENCH_ROOT", str(ROOT / "VLABench"))

from VLABench.envs import load_env  # noqa: E402


class LoadEnvRandomStateTest(unittest.TestCase):
    def make_env(self, **kwargs):
        robot_constructor = Mock(return_value=object())
        task_constructor = Mock(return_value=object())
        with patch("VLABench.envs.register.load_robot", return_value=robot_constructor), \
             patch("VLABench.envs.register.load_task", return_value=task_constructor), \
             patch("VLABench.envs.LM4ManipDMEnv") as env_constructor:
            load_env("select_mahjong", **kwargs)
        return task_constructor, env_constructor

    def test_integer_seed_reaches_composer_rng(self):
        task_constructor, env_constructor = self.make_env(random_state=42)
        self.assertNotIn("random_state", task_constructor.call_args.kwargs)
        state = env_constructor.call_args.kwargs["random_state"]
        self.assertIsInstance(state, np.random.RandomState)
        np.testing.assert_array_equal(state.randint(0, 100, 5), np.random.RandomState(42).randint(0, 100, 5))

    def test_random_state_instance_is_forwarded_unchanged(self):
        state = np.random.RandomState(123)
        task_constructor, env_constructor = self.make_env(random_state=state)
        self.assertNotIn("random_state", task_constructor.call_args.kwargs)
        self.assertIs(env_constructor.call_args.kwargs["random_state"], state)


if __name__ == "__main__":
    unittest.main()
