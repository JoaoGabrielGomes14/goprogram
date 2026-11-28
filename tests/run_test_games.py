import os
from encoding_logic.sfg_decoder import parse_text
from go_logic.goprogram import Board
folder = "training_data/sgf/test/0000"
def test_import_files(folder:str)->None:
    """try to see if you can enter the folder and run games"""
    passed = 0
    failed = 0
    for file_name in sorted(os.listdir(folder)):
        if not file_name.endswith(".sgf"):
            continue
        path = os.path.join(folder, file_name)
        with open(path,encoding="latin-1") as f:
            text = f.read()
        try:
            board = run_game(text)             
            passed += 1
        except Exception as error:
            failed += 1
            print(f"{file_name}: {error}")

    print(f"{passed} passed, {failed} failed")


def run_game(text:str):
    analize = parse_text(text)             
    size = analize["SZ"]
    komi = analize["KM"]

    board = Board(size=size,komi=komi)
    plays = analize["plays"]

    for player,move in plays:
        if player in ("AB","AW") and move is not None:   
            board.cells[move] = -1 if player == "AB" else 1
            board.available_plays.remove(move)
    board.history = {board.cells.tobytes()}

    for player,move in plays:
        if player in ("AB","AW"):           
            continue
        if player == "B":
            board.turn = -1
        elif player == "W":
            board.turn = 1
        if move is None:
            board.pass_turn()
        else:
            board.play_turn(move)
                                         
    print(board.cells)
    print(board.score())