"""HTTP contract tests for Node 1 edge navigation and local fallback."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from navigation.edge_client import EdgeNavClient


class EdgeApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    step_status_code = 200

    def log_message(self, format, *args):
        pass

    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(
                200,
                {"status": "ONLINE", "algorithm": "Dynamic Physarum Solver"},
            )
            return
        self._send_json(404, {"detail": "Not found"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(body)

        if self.path == "/plan_route":
            waypoints = [[float(x), 0.0, 0.0] for x in range(21)]
            self._send_json(
                200,
                {
                    "status": "SUCCESS",
                    "route_id": "test-route",
                    "origin": [0.0, 0.0],
                    "destination": [20.0, 0.0],
                    "total_distance_m": 20.0,
                    "waypoints": waypoints,
                    "maneuvers": ["LANEFOLLOW"] * len(waypoints),
                },
            )
            return

        if self.path == "/navigation/step":
            if self.step_status_code != 200:
                self._send_json(self.step_status_code, {"detail": "Unavailable"})
                return
            self._send_json(
                200,
                {
                    "route_id": payload["route_id"],
                    "nav_steer": 0.0,
                    "throttle_hint": 0.3,
                    "brake_hint": 0.0,
                    "target_speed_kmh": 25.0,
                    "maneuver": "LANEFOLLOW",
                    "nav_state": "FOLLOWING",
                    "remaining_distance_m": 20.0,
                    "route_progress_pct": 0.0,
                    "needs_replan": False,
                },
            )
            return

        self._send_json(404, {"detail": "Not found"})


class TestEdgeClientAndFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), EdgeApiHandler)
        cls.server_thread = threading.Thread(
            target=cls.server.serve_forever,
            daemon=True,
        )
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server_thread.join(timeout=2.0)

    def setUp(self):
        EdgeApiHandler.step_status_code = 200

    def test_edge_contract_and_local_fallback(self):
        client = EdgeNavClient(
            base_url=self.base_url,
            step_timeout_s=0.5,
        )
        try:
            health = client.check_health()
            self.assertIsNotNone(health)
            self.assertEqual(health["status"], "ONLINE")

            plan = client.plan_route(
                map_name="Town04",
                origin=(0.0, 0.0, 0.0),
                destination=(20.0, 0.0),
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.route_id, "test-route")
            self.assertEqual(len(plan.polyline_2d), 21)

            instruction = client.step_navigation(
                x=0.0, y=0.0, yaw_deg=0.0, speed_kmh=15.0
            )
            self.assertFalse(instruction.using_fallback)
            self.assertEqual(instruction.nav_state, "FOLLOWING")
            self.assertLess(instruction.latency_ms, 500.0)

            EdgeApiHandler.step_status_code = 503
            fallback = client.step_navigation(
                x=0.0, y=0.0, yaw_deg=0.0, speed_kmh=15.0
            )
            self.assertTrue(fallback.using_fallback)
            self.assertEqual(fallback.maneuver, "FALLBACK")
            self.assertEqual(fallback.nav_state, "FOLLOWING")

            blocked = client.step_navigation(
                x=0.0,
                y=0.0,
                yaw_deg=0.0,
                speed_kmh=15.0,
                failsafe_blocked=True,
            )
            self.assertEqual(blocked.nav_state, "BLOCKED")
            self.assertEqual(blocked.brake_hint, 1.0)
            self.assertEqual(blocked.throttle_hint, 0.0)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
