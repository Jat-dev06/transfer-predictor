import io
import unittest
from unittest.mock import patch

import pandas as pd

import rumours


class RumoursMatchingTests(unittest.TestCase):
    def setUp(self):
        self.players_df = pd.DataFrame([
            {"player_id": 101, "name": "Kolo Touré", "season": 2015, "position": "Defender", "league": "Premier League"},
            {"player_id": 102, "name": "Timo Werner", "season": 2024, "position": "Attack", "league": "Premier League"},
            {"player_id": 103, "name": "Jude Bellingham", "season": 2024, "position": "Midfield", "league": "LaLiga"},
        ])
        self.name_index = rumours._name_index(self.players_df)

        self.pep = {"name": "Pep Guardiola", "club": "Manchester City", "league": "Premier League", "risk": 12}
        self.arteta = {"name": "Mikel Arteta", "club": "Arsenal FC", "league": "Premier League", "risk": 8}
        self.werner_coach = {"name": "Ole Werner", "club": "SV Werder Bremen", "league": "Bundesliga", "risk": 22}
        self.maestro_coach = {"name": "Nestor El Maestro", "club": "Al-Najma Sport Club", "league": "Other", "risk": 40}
        self.short_coach = {"name": "Craig Short", "club": "Some Club", "league": "Other", "risk": 30}
        self.xabi = {"name": "Xabi Alonso", "club": "Real Madrid", "league": "LaLiga", "risk": None}
        self.diego_alonso = {"name": "Diego Alonso", "club": "Panathinaikos", "league": "Other", "risk": 35}
        self.marco_silva = {"name": "Marco Silva", "club": "Fulham FC", "league": "Premier League", "risk": 25}
        self.other_silva = {"name": "Carlos Silva", "club": "Union Magdalena", "league": "Other", "risk": 55}

        self.coach_index = {
            "pep guardiola": self.pep,
            "guardiola": self.pep,
            "mikel arteta": self.arteta,
            "arteta": self.arteta,
            "ole werner": self.werner_coach,
            "werner": self.werner_coach,
            "nestor el maestro": self.maestro_coach,
            "maestro": self.maestro_coach,
            "craig short": self.short_coach,
            "short": self.short_coach,
            "xabi alonso": self.xabi,
            "diego alonso": self.diego_alonso,
            "marco silva": self.marco_silva,
            "carlos silva": self.other_silva,
        }
        self.ambiguous = {
            "alonso": [self.xabi, self.diego_alonso],
            "silva": [self.marco_silva, self.other_silva],
        }

    def test_norm_folds_accents(self):
        self.assertEqual(rumours._norm("José Mourinho"), "jose mourinho")
        self.assertEqual(rumours._norm("Kolo Touré"), "kolo toure")

    def test_unique_coach_surname_matches_without_duplicate(self):
        hits = rumours._match_coaches("Guardiola says City target new midfielder", self.coach_index, self.ambiguous)
        self.assertEqual([c["name"] for c in hits], ["Pep Guardiola"])

        hits_full = rumours._match_coaches("Pep Guardiola says Guardiola wants stability", self.coach_index, self.ambiguous)
        self.assertEqual([c["name"] for c in hits_full], ["Pep Guardiola"])

    def test_lowercase_and_hyphen_words_do_not_false_positive(self):
        text = "Short-term deal agreed for midfield maestro this summer"
        hits = rumours._match_coaches(text, self.coach_index, self.ambiguous)
        self.assertEqual(hits, [])

    def test_matched_player_masks_coach_surname_collision(self):
        text = "Timo Werner linked with summer move to Spain"
        players = rumours._match_players(text, self.name_index, self.players_df)
        self.assertEqual([p["name"] for p in players], ["Timo Werner"])
        coaches = rumours._match_coaches(text, self.coach_index, self.ambiguous, matched_players=players)
        self.assertEqual(coaches, [])

    def test_ambiguous_surname_resolves_with_club_affix_stripping(self):
        hits = rumours._match_coaches("Fulham boss Silva wants talks over striker deal", self.coach_index, self.ambiguous)
        self.assertEqual([c["name"] for c in hits], ["Marco Silva"])

        hits_xabi = rumours._match_coaches("Alonso ready to take over at Real Madrid", self.coach_index, self.ambiguous)
        self.assertEqual([c["name"] for c in hits_xabi], ["Xabi Alonso"])

        hits_silent = rumours._match_coaches("Alonso linked with summer move", self.coach_index, self.ambiguous)
        self.assertEqual(hits_silent, [])

    def test_player_matching_handles_accents_and_boundaries(self):
        hits = rumours._match_players("Kolo Toure agrees loan move", self.name_index, self.players_df)
        self.assertEqual([p["pid"] for p in hits], [101])

        no_hits = rumours._match_players("Jude Bellinghamborough wants a move", self.name_index, self.players_df)
        self.assertEqual(no_hits, [])

    def test_fetch_rumours_parses_and_caches(self):
        html = (
            '{"headline": "Arsenal boss Arteta wants Bellingham", "url": "https://example.com/1", '
            '"datePublished": "2026-12-01T10:00:00Z", '
            '"articleBody": "Mikel Arteta and Jude Bellingham are in talks over a major summer transfer deal.", '
            '"publisher": {}}'
        ).encode("utf-8")

        class FakeResp(io.BytesIO):
            pass

        old_cache = dict(rumours._cache)
        old_name_idx = dict(rumours.NAME_INDEX)
        old_coach_idx = dict(rumours.COACH_INDEX)
        old_amb = dict(rumours.COACH_AMBIGUOUS)
        try:
            rumours._cache.clear()
            rumours._cache.update({"t": 0, "items": []})
            rumours.NAME_INDEX = self.name_index
            rumours.COACH_INDEX = self.coach_index
            rumours.COACH_AMBIGUOUS = self.ambiguous

            with patch("rumours.urllib.request.urlopen", return_value=FakeResp(html)) as mock_open:
                items = rumours.fetch_rumours(self.players_df)
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0]["players"][0]["name"], "Jude Bellingham")
                self.assertEqual(items[0]["coaches"][0]["name"], "Mikel Arteta")
                # Second call uses TTL cache
                items2 = rumours.fetch_rumours(self.players_df)
                self.assertEqual(len(items2), 1)
                self.assertEqual(mock_open.call_count, 1)
        finally:
            rumours._cache.clear()
            rumours._cache.update(old_cache)
            rumours.NAME_INDEX = old_name_idx
            rumours.COACH_INDEX = old_coach_idx
            rumours.COACH_AMBIGUOUS = old_amb


if __name__ == "__main__":
    unittest.main()
