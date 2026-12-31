"""Connects this repository to a local copy of the course repository.

The scan, the ten test cases and a few helper modules (scene.py, testcase.py)
belong to the course and are not copied here. Clone them next to this repository
(see README) or point the COURSE_HW2 environment variable at the hw2/ folder.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COURSE = os.path.abspath(os.environ.get(
    "COURSE_HW2", os.path.join(ROOT, "..", "physicalai26-hw", "hw2")))
RULES = os.path.join(ROOT, "ontology", "rules.ttl")
OUTPUT = os.path.join(ROOT, "output")     # map.npz and <case>/record.ttl are written here

if not os.path.exists(os.path.join(COURSE, "testcases.json")):
    raise SystemExit(
        f"Course files not found in {COURSE}.\n"
        "Clone https://github.com/HCIS-Lab/physicalai26-hw (commit 9ec6d29) next to this\n"
        "repository, or set COURSE_HW2 to its hw2/ folder.")

sys.path.insert(0, COURSE)
_here = os.getcwd()
os.chdir(COURSE)           # scene.py opens semantic_classes.json by a relative path
try:
    import paths
    import scene
    import testcase
finally:
    os.chdir(_here)

from scene import (PROJECTION, SEMANTIC_COLORS, load_map, pixel_to_world, save_map,
                   semantic_color, world_to_pixel)

MAP_NAME = paths.MAP_NAME
RECORD_NAME = paths.RECORD_NAME


def load_scan():
    """The raw scan as (points in metres, colours)."""
    return scene.load_scan(os.path.join(COURSE, paths.POINT_CLOUD_DATA),
                           os.path.join(COURSE, paths.COLOR_DATA))


def load_cases(case_id=None):
    """All ten test cases, or just the named one."""
    return testcase.select_cases(os.path.join(COURSE, paths.TESTCASES), case_id)
