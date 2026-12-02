import unittest
from unittest.mock import patch

import app as web_app


class AppRoutesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        web_app.app.testing = True
        cls.client = web_app.app.test_client()
        cls.sample_pid = int(web_app.latest.iloc[0]["player_id"])
        cls.other_pid = int(web_app.latest.iloc[1]["player_id"])
        cls.sample_coach = str(web_app.coach_radar.iloc[0]["manager"]) if not web_app.coach_radar.empty else None
        cls.sample_club = str(web_app._club_counts.index[0]) if len(web_app._club_counts) else None

    def test_html_pages(self):
        for route in ["/", "/coaches", "/scout", "/compare", "/backtest", f"/player/{self.sample_pid}"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"GET {route} failed")

        if self.sample_coach:
            resp = self.client.get(f"/coach/{self.sample_coach}")
            self.assertEqual(resp.status_code, 200)

        self.assertEqual(self.client.get("/player/999999999").status_code, 404)
        self.assertEqual(self.client.get("/coach/nonexistent_coach_xyz").status_code, 404)

    def test_search_and_predict_apis(self):
        self.assertEqual(self.client.get("/api/search?q=a").get_json(), [])
        res = self.client.get("/api/search?q=bellingham")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIsInstance(data, list)

        pred = self.client.get(f"/api/predict?player_id={self.sample_pid}")
        self.assertEqual(pred.status_code, 200)
        pdata = pred.get_json()
        for key in ("name", "season", "prob", "fee", "why", "destinations", "similar", "seasons"):
            self.assertIn(key, pdata)
        self.assertGreaterEqual(pdata["prob"], 0.0)
        self.assertLessEqual(pdata["prob"], 1.0)

        self.assertEqual(self.client.get("/api/predict?player_id=999999999").status_code, 404)

        nan_foot = web_app.latest[web_app.latest["foot"].isna()]
        if not nan_foot.empty:
            nan_pid = int(nan_foot.iloc[0]["player_id"])
            self.assertEqual(self.client.get(f"/api/predict?player_id={nan_pid}").status_code, 200)
            self.assertEqual(self.client.get(f"/player/{nan_pid}").status_code, 200)

    def test_toprisk_latest_and_coach_radar_apis(self):
        top = self.client.get("/api/toprisk?n=5")
        self.assertEqual(top.status_code, 200)
        self.assertEqual(len(top.get_json()), 5)

        latest = self.client.get("/api/latest-transfers?n=5")
        self.assertEqual(latest.status_code, 200)
        self.assertLessEqual(len(latest.get_json()), 5)

        radar = self.client.get("/api/coach-radar?n=5")
        self.assertEqual(radar.status_code, 200)
        self.assertLessEqual(len(radar.get_json()), 5)

    def test_scout_and_compare_apis(self):
        self.assertEqual(self.client.get("/api/scout").status_code, 400)
        self.assertEqual(self.client.get("/api/scout?club=NotARealClubXYZ").status_code, 404)

        if self.sample_club:
            clubs = self.client.get("/api/clubs").get_json()
            self.assertTrue(len(clubs) > 0)
            scout = self.client.get(f"/api/scout?club={self.sample_club}")
            self.assertEqual(scout.status_code, 200)
            sdata = scout.get_json()
            self.assertEqual(sdata["club"], self.sample_club)
            self.assertIn("targets", sdata)

        self.assertEqual(self.client.get("/api/compare").status_code, 400)
        self.assertEqual(self.client.get("/api/compare?a=999999999&b=999999998").status_code, 404)
        cmp_res = self.client.get(f"/api/compare?a={self.sample_pid}&b={self.other_pid}")
        self.assertEqual(cmp_res.status_code, 200)
        cdata = cmp_res.get_json()
        self.assertIn("a", cdata)
        self.assertIn("b", cdata)
        self.assertIn("verdict", cdata)

    def test_rumours_api_attaches_verdicts_and_coaches(self):
        row = web_app.latest.iloc[0]
        fake_item = [{
            "headline": f"Arteta eyes {row['name']}",
            "body": "Talks under way for a transfer deal.",
            "time": "2026-12-01T10:00:00Z",
            "players": [{
                "name": str(row["name"]),
                "pid": int(row["player_id"]),
                "season": int(row["season"]),
                "position": str(row["position"]),
                "league": str(row["league"]),
            }],
            "coaches": [{"name": "Mikel Arteta", "club": "Arsenal FC", "league": "Premier League", "risk": 8}],
        }]
        with patch("app.rumours_mod.fetch_rumours", return_value=fake_item):
            resp = self.client.get("/api/rumours")
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertEqual(len(payload["items"]), 1)
            player_out = payload["items"][0]["players"][0]
            self.assertIsNotNone(player_out["prob"])
            self.assertIsNotNone(player_out["fee"])
            self.assertEqual(payload["items"][0]["coaches"][0]["name"], "Mikel Arteta")


if __name__ == "__main__":
    unittest.main()
