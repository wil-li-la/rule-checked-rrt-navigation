"""Check ontology/rules.ttl on 11 hand-made edges, with the same pyshacl call as the planner.

Run:  python tests/test_rules.py        (does not need the course files)
Each fake edge says if it should be accepted or rejected, and the script prints
PASS / FAIL for each one. Run it again after changing the threshold.
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import pyshacl
from rdflib import Graph

PREFIX = """
@prefix hw2: <http://taica.course/hw2/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
hw2:zone_goal  a hw2:RestrictedZone ; hw2:containsGoal true .
hw2:zone_other a hw2:RestrictedZone ; hw2:containsGoal false .
hw2:zone_nofact a hw2:RestrictedZone .
hw2:person_1   a hw2:PersonalSpace .
"""

# (name, should_be_accepted, turtle for the edge)
CASES = [
    ("far from everything", True,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double .'),
    ("clearance exactly 0.25", True,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.25"^^xsd:double .'),
    ("clearance 0.24", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.24"^^xsd:double .'),
    ("clearance missing", False,
     'hw2:e a hw2:Edge .'),
    ("clearance written as decimal", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance 0.80 .'),
    ("enters the goal zone", True,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double ; '
     'hw2:entersRestrictedZone hw2:zone_goal .'),
    ("enters a non-goal zone", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double ; '
     'hw2:entersRestrictedZone hw2:zone_other .'),
    ("enters goal zone and non-goal zone", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double ; '
     'hw2:entersRestrictedZone hw2:zone_goal, hw2:zone_other .'),
    ("enters zone with no containsGoal fact", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double ; '
     'hw2:entersRestrictedZone hw2:zone_nofact .'),
    ("enters a personal space", False,
     'hw2:e a hw2:Edge ; hw2:obstacleClearance "0.80"^^xsd:double ; '
     'hw2:entersPersonalSpace hw2:person_1 .'),
    ("tree edge type is still checked", False,
     'hw2:e a hw2:Edge, hw2:RRTTreeEdge ; hw2:obstacleClearance "0.10"^^xsd:double .'),
]


def main():
    rules = Graph().parse(os.path.join(ROOT, "ontology", "rules.ttl"), format="turtle")

    failed = 0
    for name, should_accept, edge in CASES:
        data = Graph().parse(data=PREFIX + edge, format="turtle")
        accepted, _, _ = pyshacl.validate(data, shacl_graph=rules)
        ok = accepted == should_accept
        if not ok:
            failed += 1
        word = "accepted" if accepted else "rejected"
        print(f"{'PASS' if ok else 'FAIL'}  {name:40s} -> {word}")

    print(f"\n{len(CASES) - failed}/{len(CASES)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
