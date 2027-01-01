from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.paths import SGF_FOLDER
import numpy as np
from pathlib import Path

TEMPORARY_FILE =SGF_FOLDER / "test/0000/00000000.sgf"

def read_sgf(path:Path)->SGFGame | None: #returns None if its not a viable game 
    with open(path,"r",encoding="latin-1") as file:
        file_text = file.read()

    file_text = file_text.split("\n")
    game_result = None
    game_handycap = None
    game_komi = None
    game_handycap_moves = []
    game_moves = []
    for line in file_text:
        if line[:2] == "SZ":
            size = line[3:5] #the two digits of the size 
            if size != "19":
                return None
        
        if line[:2] == "HA":
            if len(line) > 3:
                handycap = line[3]
                try:
                    handycap = int(handycap)
                    game_handycap = handycap
                except ValueError:
                    game_handycap = 0

        if line[:2] == "RE":
            if len(line) > 3:
                result = line[3]
                if result == "B":
                    game_result = 0
                elif result == "W":
                    game_result = 1

        
        if line[:2] == "KM":
            komi = ""
            for position_in_line in range(3, len(line)):
                if line[position_in_line] == "]":
                    break
                komi += line[position_in_line]
            if komi != "":
                try:
                    game_komi = float(komi)
                except ValueError:
                    game_komi = None
            else:
                game_komi = 0



        if line[:1] == ";":
            property_name = ""
            position_in_line = 0
            while position_in_line < len(line):
                character = line[position_in_line]
                if character == "[":
                    letters = ""
                    position_in_line += 1
                    while line[position_in_line] != "]":
                        letters += line[position_in_line]
                        position_in_line += 1
                    if property_name == "AB":
                        if letters_to_point(letters) != 361:
                            game_handycap_moves.append(letters_to_point(letters))
                    elif property_name == "B" or property_name == "W":
                        game_moves.append(letters_to_point(letters))
                    property_name = ""
                elif character != ";":
                    property_name += character
                position_in_line += 1 
    if game_result is None or game_komi is None or game_moves == []:
        return None
            
    return SGFGame(winner=np.uint8(game_result),komi=np.float16(game_komi),handycap=game_handycap_moves,moves=game_moves)       
    


ALPHABET = "abcdefghijklmnopqrs"

def letter_to_number(letter: str) -> int:
    for position in range(19):
        if ALPHABET[position] == letter:
            return position

    raise ValueError(f"{letter} is not a place on the board")



def letters_to_point(letters: str) -> np.uint16:
    
    if letters == "" or letters == "tt":
        return np.uint16(361)
    
    collumn = letter_to_number(letters[0])
    row = letter_to_number(letters[1])
    return np.uint16(row * 19 + collumn)





