from pathlib import Path
import sys
import unittest

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from m6_routing_cases import RoutingRejectionCases


class GoldenRoutingTests(RoutingRejectionCases, unittest.TestCase):
    pass
