from go_engine.sgf_processing.read_sgf import read_sgf
from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.sgf_processing.play_game import PlayGame
from pathlib import Path
from go_engine.custom_objects.featured_position import FeaturedPosition
from go_engine.sgf_processing.make_feature_planes import make_feature_planes
from go_engine.paths import SGF_FOLDER


def main(folder:str,max_games:int):
    folderpath = Path(folder)
    seen_games = 0 
    errors = 0
    start = 5000
    total_positions = 0
    for path in folderpath.rglob("*.sgf"):
        if seen_games >=max_games:
            print(errors)
            return errors,total_positions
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
            total_positions += 1
        #print(basic_position.board)
        if start % 5000 == 0:
            print(basic_position.winner)
            print(f"total games seen {start -5000}")
            print(f"total positions: {total_positions}")
        start +=1
        
        
        #test featured positions
        featured_position = make_feature_planes(basic_position)
        if start % 10000 == 0:
             
            print(f"{featured_position.player}  this is a featured position player")






    return errors,total_positions


if __name__ == "__main__":
    max_games = 100000000000 
    errors ,total_positions= main(folder=SGF_FOLDER,max_games=max_games)
    if errors is not None:
        percentage_errors = (errors / max_games) * 100
    else:
        percentage_errors = -1
    print(f"There was a total of {errors} errors in a total of {max_games} games with a ratio of {percentage_errors}% errors, \n There is a total of {total_positions} different positions")

