from rewrite.read_sgf import read_sgf
from rewrite.game_in_sgf_structure import SGFGame
from rewrite.basic_position import BasicPosition
from rewrite.play_game import PlayGame
from pathlib import Path

def main(folder:str,max_games:int):
    folderpath = Path(folder)
    seen_games = 0 
    errors = 0

    for path in folderpath.rglob("*.sgf"):
        if seen_games >=max_games:
            print(errors)
            return 0
        seen_games+=1
        game_text = read_sgf(path)
        if game_text is None:
            errors += 1
            continue

        game_lenght = len(game_text.moves)
        current_move = 0 

        playable_game = PlayGame(game_text)
        
        playable_game.apply_handycap()
        basic_position = playable_game.give_position()
        while current_move < game_lenght:
            basic_position = playable_game.play_move()
        #    print(basic_position.next_play)
            current_move+=1
        #print(basic_position.board)
    

if __name__ == "__main__":
    main(folder="/home/joao/Desktop/go-engine/training_data/sgf/test/",max_games=5000)
