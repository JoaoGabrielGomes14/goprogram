##make the basic rules of stuff
import numpy  as np
from numpy.typing import NDArray
"""These rules appear in "The Rules and Elements of Go" by James Davies.[6] 
They assume familiarity with the equipment used to play Go, for which one may refer to § Elements of the game below.

Notes: The words move and territory are used differently here than elsewhere in this article; play and area, respectively, are used instead.
 A clarification to rule 5 is added in parentheses.

    The board is empty at the onset of the game (unless players agree to place a handicap).
    Black makes the first move, after which White and Black alternate.
    A move consists of placing one stone of one's own color on an empty intersection on the board.
    A player may pass their turn at any time.
    A stone or solidly connected group of stones of one color is captured and removed from the board when all the intersections directly adjacent to it are occupied by the enemy.
      (Capture of the enemy takes precedence over self-capture.)
    If a stone or solidly connected group of stones of one color is enclosed and will eventually be captured, they are removed as captured at the end of the game.
    No stone may be played so as to recreate a former board position.
    Two consecutive passes end the game.
    A player's area consists of all the points the player has either occupied or surrounded.
    The player with more area wins.

These rules rely on common sense to make notions such as "connected group" and "surround" precise.
 What is here called a "solidly connected group of stones" is also called a chain."""

class Board:
    def __init__(self,size:int = 19,komi:float=0.5):
        self.size = size
        self.cells = np.zeros(size**2,dtype=np.int8)
        self.turn = -1 #make -1 for black 1 for white
        self.available_plays = list(range(size**2)) #indices where we can play
        self.komi = komi #points given to white for playing second
        self.last_turn_was_pass = False #game ends after 2 passes in a row
        self.game_over = False
        self.ko_point = None #cell where the next player can't play because of ko, None if there is none
        self.history = {self.cells.tobytes()} #every board position seen so far, for superko (rule 7)
 
 
    def play_turn(self,play:int):
        if self.game_over:
            raise ValueError("Invalid play, the game is over")
        row = play//self.size
        collumn = play % self.size
        if play not in self.available_plays:
            return
            raise ValueError(f"Invalid play, the cell ({collumn},{row}) is already full")
 
        captured = self.is_capturing(play,self.turn)
        self.cells[play] = self.turn
        if not captured and self.is_dead(play,self.turn): #prevent suicide
            self.cells[play] = 0
            return
            raise ValueError(f"Invalid play, the cell ({collumn},{row}) is suicide")
 
        for stone in captured: #remove captured stones
            self.cells[stone] = 0
 
        position = self.cells.tobytes()
        if position in self.history: #positional superko, undo everything
            for stone in captured:
                self.cells[stone] = self.turn*-1
            self.cells[play] = 0
            return
            raise ValueError(f"Invalid play, the cell ({collumn},{row}) repeats a former position")
        self.history.add(position)
        self.ko_point = self.find_ko_point(play,captured)
 
        self.available_plays.extend(captured)
        self.available_plays.remove(play)
        self.last_turn_was_pass = False
        self.turn *= -1
 
 
    def pass_turn(self):
        if self.game_over:
            return
            raise ValueError("Invalid pass, the game is over")
        self.ko_point = None
        if self.last_turn_was_pass is True:
            self.game_over = True
        self.last_turn_was_pass = True
        self.turn *= -1
  
 
    def find_ko_point(self,play:int,captured:set):
        """simple ko: a lone stone captured exactly one stone and now has only one liberty"""
        if len(captured) != 1:
            return None
        row = play // self.size
        collumn = play % self.size
        neighbours = []
        if row < self.size - 1:
            neighbours.append(play+self.size)
        if row > 0:
            neighbours.append(play-self.size)
        if collumn < self.size - 1:
            neighbours.append(play+1)
        if collumn > 0:
            neighbours.append(play-1)

        friends = 0
        empty = 0
        for neighbour in neighbours:
            if self.cells[neighbour] == self.turn:
                friends += 1
            elif self.cells[neighbour] == 0:
                empty += 1
        if friends == 0 and empty == 1:
            return list(captured)[0]
        return None


    def is_dead(self,cell:int,color:int,already_visited=None)->bool:
        "recursively try to follow the group until dead end or liberty found"
        if already_visited is None:
            already_visited = {cell}
        row = cell // self.size
        collumn = cell % self.size
        possible_liberties = []
        
        if row < self.size - 1:
            possible_liberties.append(cell+self.size)
        if row > 0:
            possible_liberties.append(cell-self.size)
        if collumn < self.size - 1:
            possible_liberties.append(cell+1)
        if collumn > 0:
            possible_liberties.append(cell-1)
        
        for possible_liberty in possible_liberties:
            if self.cells[possible_liberty] == 0:
                return False
            elif self.cells[possible_liberty] == color and possible_liberty not in already_visited:
                already_visited.add(possible_liberty)
                if self.is_dead(possible_liberty,color,already_visited) is False: #depth first algo to search for life
                    return False
        return True
 
 
    def is_capturing(self,play:int,color:int)->set:
        """for a given play return the set of enemy stones it captures (empty set if none)"""
 
        row = play // self.size
        collumn = play % self.size
        possible_captures = []
        self.cells[play] = color
        if row < self.size - 1:
            possible_captures.append(play+self.size)
        if row > 0:
            possible_captures.append(play-self.size)
        if collumn < self.size - 1:
            possible_captures.append(play+1)
        if collumn > 0:
            possible_captures.append(play-1)
 
        captured = set()
        for capture in possible_captures:
            if self.cells[capture] == color*-1 and capture not in captured: #only enemy stones, skip groups already found
                group = {capture}
                if self.is_dead(capture,color*-1,group):
                    captured |= group #group now holds every stone of the dead group
        self.cells[play] = 0
        return captured
 
 
    def explore_empty_region(self,cell:int,region:set,border_colors:set):
        "recursively follow connected empty cells, saving which colors touch the region"
        region.add(cell)
        row = cell // self.size
        collumn = cell % self.size
        neighbours = []
        
        if row < self.size - 1:
            neighbours.append(cell+self.size)
        if row > 0:
            neighbours.append(cell-self.size)
        if collumn < self.size - 1:
            neighbours.append(cell+1)
        if collumn > 0:
            neighbours.append(cell-1)
        
        for neighbour in neighbours:
            if self.cells[neighbour] == 0 and neighbour not in region:
                self.explore_empty_region(neighbour,region,border_colors)
            elif self.cells[neighbour] != 0:
                border_colors.add(int(self.cells[neighbour]))
 
 
    def score(self)->tuple[float,float]:
        """chinese rules, count the stones and then go explore empty regions looking for scoring areas"""
        black = float(np.sum(self.cells == -1))
        white = float(np.sum(self.cells == 1)) + self.komi
        already_counted = set()
 
        for cell in range(self.size**2):
            if self.cells[cell] == 0 and cell not in already_counted:
                region:set = set()
                border_colors:set = set()
                self.explore_empty_region(cell,region,border_colors)
                already_counted |= region
                if border_colors == {-1}:
                    black += len(region)
                elif border_colors == {1}:
                    white += len(region)
                #if they are both in the set then the region is neutral and there are no points
        return black,white