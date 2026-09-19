import json
import os
import random
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("VLABENCH_ROOT", str(ROOT / "VLABench"))

from VLABench.tasks.hierarchical_tasks.primitive.select_mahjong_series import (  # noqa: E402
    SelectMahjongConfigManager,
    SelectMahjongSpatialConfigManager,
    SelectMahjongTask,
)
from VLABench.tasks.hierarchical_tasks.primitive.select_painting_series import (  # noqa: E402
    SelectPaintingConfigManager,
    SelectPaintingTask,
)
from VLABench.utils.skill_lib import SkillLib  # noqa: E402


class PickCheckerAlignmentTest(unittest.TestCase):
    def test_generated_mahjong_checker_matches_pick_instruction(self):
        random.seed(42)
        manager = SelectMahjongConfigManager("select_mahjong")
        config = manager.get_seen_task_config()["task"]
        target = manager.target_entity
        self.assertEqual(
            config["conditions"],
            {"is_grasped": {"entities": [target], "robot": "franka"}},
        )

    def test_spatial_mahjong_keeps_placement_checker(self):
        random.seed(42)
        config = SelectMahjongSpatialConfigManager("select_mahjong_spatial").get_seen_task_config()["task"]
        self.assertIn("contain", config["conditions"])

    def test_generated_painting_checker_targets_the_painting(self):
        random.seed(42)
        manager = SelectPaintingConfigManager("select_painting")
        config = manager.get_seen_task_config()["task"]
        style = manager.target_entity
        self.assertEqual(
            config["conditions"],
            {"is_grasped": {"entities": [f"{style.lower()}_painting"], "robot": "franka"}},
        )

    def test_saved_evaluation_configs_use_pick_checkers(self):
        track_dir = ROOT / "VLABench/configs/evaluation/tracks"
        failures = []
        for path in sorted(track_dir.glob("track_*.json")):
            data = json.loads(path.read_text())
            for task_name in ("select_mahjong", "select_painting"):
                for index, config in enumerate(data.get(task_name, [])):
                    task = config["task"]
                    condition = task["conditions"].get("is_grasped")
                    if condition is None:
                        failures.append((path.name, task_name, index, "missing grasp checker"))
                        continue
                    target = condition["entities"][0]
                    if target not in {item["name"] for item in task["components"]}:
                        failures.append((path.name, task_name, index, "unknown target"))
                    style_or_tile = task["target_entity"][0]
                    expected = (
                        style_or_tile if task_name == "select_mahjong"
                        else f"{style_or_tile.lower()}_painting"
                    )
                    if target != expected:
                        failures.append((path.name, task_name, index, "wrong target"))
                    if condition["robot"] != "franka":
                        failures.append((path.name, task_name, index, "unexpected robot"))
        self.assertEqual(len(failures), 0, f"first inconsistent configs: {failures[:3]}")

    def test_base_mahjong_expert_only_picks(self):
        task = SimpleNamespace(
            task_name="select_mahjong", target_entity="1_man", target_container="placemat",
            config={"task": {"conditions": {"is_grasped": {
                "entities": ["1_man"], "robot": "franka"
            }}}},
        )
        skills = SelectMahjongTask.get_expert_skill_sequence(task, None)
        self.assertEqual([skill.func for skill in skills], [SkillLib.pick])

    def test_spatial_mahjong_expert_still_places(self):
        task = SimpleNamespace(
            task_name="select_mahjong_spatial", target_entity="1_man",
            target_container="placemat",
            config={"task": {"conditions": {"contain": {
                "entities": ["1_man"], "container": "placemat"
            }}}},
        )
        skills = SelectMahjongTask.get_expert_skill_sequence(task, None)
        self.assertEqual([skill.func for skill in skills], [SkillLib.pick, SkillLib.place])

    def test_saved_mahjong_expert_uses_entity_name(self):
        task = SimpleNamespace(
            task_name="select_mahjong", target_entity=["1_man"],
            target_container="placemat",
            config={"task": {"conditions": {"is_grasped": {
                "entities": ["1_man"], "robot": "franka"
            }}}},
        )
        skills = SelectMahjongTask.get_expert_skill_sequence(task, None)
        self.assertEqual(skills[0].keywords["target_entity_name"], "1_man")

    def test_base_painting_expert_picks_target_painting(self):
        class Button:
            def get_xpos(self, physics):
                return [0, 0, 0]

        task = SimpleNamespace(
            config={"task": {"conditions": {"is_grasped": {
                "entities": ["ukiyo-e_painting"], "robot": "franka"
            }}}},
            target_button="button0",
            entities={"button0": Button()},
        )
        skills = SelectPaintingTask.get_expert_skill_sequence(task, None)
        self.assertEqual([skill.func for skill in skills], [SkillLib.pick])
        self.assertEqual(skills[0].keywords["target_entity_name"], "ukiyo-e_painting")
        self.assertEqual(skills[0].keywords["motion_planning_kwargs"], {"z_threshold": 0.75})

    def test_grasp_checked_paintings_have_free_joints(self):
        import VLABench.robots  # noqa: F401
        import VLABench.tasks  # noqa: F401
        from VLABench.envs import load_env

        track = ROOT / "VLABench/configs/evaluation/tracks/track_1_in_distribution.json"
        config = json.loads(track.read_text())["select_painting"][0]
        env = load_env("select_painting", episode_config=config, eval=True, run_mode="eval")
        model = env.physics.model
        free_joints = {
            model.id2name(index, "joint")
            for index in range(model.njnt)
            if model.jnt_type[index] == 0
        }
        paintings = {
            component["name"] for component in config["task"]["components"]
            if component["name"].endswith("_painting")
        }
        self.assertTrue(paintings)
        self.assertTrue({f"{name}/" for name in paintings} <= free_joints)


if __name__ == "__main__":
    unittest.main()
