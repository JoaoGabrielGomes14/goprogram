##takes in a position and should give out an object in compressed form to make shards and then batches
## layout of the output  
# two planes of 361 bits(size of board) each corresponds to either 0 or 1 for a stone there
# one plane is my stones other is enemy stones 
#9 bits needed for the played move, add padding to make a total of 92 bytes
#should be a numpy array so it can decode and shufle fast
from go_logic.goprogram import Board
import numpy as np
from numpy.typing import NDArray
from encoding_logic.sfg_decoder import parse_text


BITS: int = 736                                  # 92 bytes * 8 bits
MOVE_BITS: NDArray[np.int64] = np.arange(8, -1, -1)   # [8, 7, 6, 5, 4, 3, 2, 1, 0]
PASS = 361


def encode_position(cells: NDArray[np.int8], turn: int, move: int, won: int) -> NDArray[np.uint8]:
   
    bits: NDArray[np.uint8] = np.zeros(BITS, dtype=np.uint8)
    bits[0:361]   = (cells == turn)
    bits[361:722] = (cells == -turn)
    bits[722:731] = (move >> MOVE_BITS) & 1
    bits[731]     = won
    bits[732]     = (turn == -1)
    return np.packbits(bits)

#text of the sgf
def encode_game(game: str) -> NDArray[np.uint8]:
    """replay one game and give the encoded position"""
    empty: NDArray[np.uint8] = np.zeros((0, 92), dtype=np.uint8)
    total_game: list[NDArray[np.uint8]] = []
 
    game_settings = parse_text(game)
 
    
    size: int = game_settings["SZ"]
    komi: float = game_settings["KM"]
    if size != 19:
        return empty
 
    
    result: str = game_settings["RE"] or ""
    if result[:1] == "B":
        winner = -1
    elif result[:1] == "W":
        winner = 1
    else:
        return empty #TODO make this replay the game to find the one by counting score                              
 
    board = Board(komi=komi, size=size)
    moves = game_settings["plays"]
 
    #handycap
    for who, move in moves:
        if who in ("AB", "AW") and move is not None:
            board.cells[move] = -1 if who == "AB" else 1
            board.available_plays.remove(move)
    board.history = {board.cells.tobytes()}
 
    #cycle
    for who, move in moves:
        if who in ("AB", "AW"):
            continue                             
        board.turn = -1 if who == "B" else 1      
 
        label: int = PASS if move is None else move
        won: int = 1 if winner == board.turn else 0
        total_game.append(encode_position(cells=board.cells, turn=board.turn, move=label, won=won)) #make the list of positions
 
        if move is None:                          
            board.pass_turn()
        else:
            board.play_turn(move)
 
    if not total_game:                           
        return empty
    return np.stack(total_game)                  
