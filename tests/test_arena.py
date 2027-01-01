from go_engine.players.arena import Arena

PASS = 361


class FakePlayerAlwaysPasses():
    def inference(self,position):
        return PASS


def test_white_wins_by_komi_when_player_one_is_black():
    #both players pass right away, the empty board gives white the komi
    arena = Arena(FakePlayerAlwaysPasses(),FakePlayerAlwaysPasses())
    winner,history = arena.start_game(True)
    assert winner == "Player 2"
    assert history == [PASS,PASS]


def test_white_wins_by_komi_when_player_one_is_white():
    arena = Arena(FakePlayerAlwaysPasses(),FakePlayerAlwaysPasses())
    winner,history = arena.start_game(False)
    assert winner == "Player 1"
    assert history == [PASS,PASS]
