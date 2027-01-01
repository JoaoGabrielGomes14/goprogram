from go_engine.custom_objects.basic_position import BasicPosition
import numpy as np

PASS = 361
NO_MORE_MOVES = 362
NO_KO = 361
UNKNOWN_WINNER = 2


class Board():
    def __init__(self,handycap:list[int],max_moves:int,komi:float=7.5):
        self.komi = komi
        self.max_moves = max_moves
        self.board = np.zeros((19,19),dtype=np.int8)
        self.history = [361,361,361,361,361,361,361,361,361,361]
        self.turn = -1
        self.ko_point = NO_KO
        self.moves_played = 0
        self.previous_positions = set()
        self.position_repeated = False
        for move in handycap:
            row,collumn = self.convert_move_into_grid_form(move)
            self.board[row][collumn] = -1
            self.turn = 1


    def copy(self):
        new_board = Board(handycap=[],max_moves=self.max_moves,komi=self.komi)
        new_board.board = self.board.copy()
        new_board.history = self.history.copy()
        new_board.turn = self.turn
        new_board.ko_point = self.ko_point
        new_board.moves_played = self.moves_played
        new_board.previous_positions = self.previous_positions.copy()
        new_board.position_repeated = self.position_repeated
        return new_board


    @staticmethod
    def convert_move_into_grid_form(move):
        row = move // 19
        collumn = move % 19
        return row,collumn


    @staticmethod
    def neighbours(row,collumn):
        result = []
        if row < 18:
            result.append((row + 1,collumn))
        if row > 0:
            result.append((row - 1,collumn))
        if collumn < 18:
            result.append((row,collumn + 1))
        if collumn > 0:
            result.append((row,collumn - 1))
        return result


    def give_position(self) -> BasicPosition:
        return BasicPosition(
                board=self.board.copy(),
                history=np.array(self.history[-10:],dtype=np.uint16),
                next_play=np.uint16(NO_MORE_MOVES),
                winner=np.int8(UNKNOWN_WINNER),
                player=np.int8(self.turn),
                ko=np.uint16(self.ko_point),
                komi=np.float16(self.komi)
                )


    def play_move(self,move:int):
        self.ko_point = NO_KO
        if move != PASS:
            row,collumn = self.convert_move_into_grid_form(move)
            self.board[row][collumn] = self.turn
            captured = self.remove_dead_enemies(row,collumn)
            if len(captured) == 1:
                self.find_ko_point(row,collumn,captured[0])

        self.history.append(move)
        self.turn = self.turn * -1
        self.moves_played += 1

        position = (self.turn,self.board.tobytes())
        if position in self.previous_positions:
            self.position_repeated = True
        self.previous_positions.add(position)


    def is_game_over(self) -> bool:
        if self.position_repeated == True:
            return True
        if self.history[-1] == PASS and self.history[-2] == PASS and self.moves_played >= 2:
            return True
        if self.moves_played >= self.max_moves:
            return True
        return False


    def remove_dead_enemies(self,row,collumn):
        enemy = self.turn * -1
        captured = []
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == enemy:
                group = set()
                liberties = set()
                self.explore_group(neighbour_row,neighbour_collumn,group,liberties)
                if len(liberties) == 0:
                    for stone_row,stone_collumn in group:
                        self.board[stone_row][stone_collumn] = 0
                        captured.append((stone_row,stone_collumn))
        return captured


    def find_ko_point(self,row,collumn,captured_stone):
        group = set()
        liberties = set()
        self.explore_group(row,collumn,group,liberties)
        if len(group) == 1 and len(liberties) == 1:
            captured_row,captured_collumn = captured_stone
            self.ko_point = captured_row * 19 + captured_collumn


    def explore_group(self,row,collumn,group,liberties):
        color = self.board[row][collumn]
        group.add((row,collumn))
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == color and (neighbour_row,neighbour_collumn) not in group:
                self.explore_group(neighbour_row,neighbour_collumn,group,liberties)
            elif self.board[neighbour_row][neighbour_collumn] == 0:
                liberties.add((neighbour_row,neighbour_collumn))


    def count_score(self):
        black_points = 0.0
        white_points = float(self.komi)
        already_counted = set()

        for row in range(19):
            for collumn in range(19):
                if self.board[row][collumn] == -1:
                    black_points += 1
                elif self.board[row][collumn] == 1:
                    white_points += 1
                elif (row,collumn) not in already_counted:
                    region = set()
                    border_colors = set()
                    self.explore_empty_region(row,collumn,region,border_colors)
                    for point in region:
                        already_counted.add(point)
                    if border_colors == {-1}:
                        black_points += len(region)
                    elif border_colors == {1}:
                        white_points += len(region)

        return black_points,white_points


    def explore_empty_region(self,row,collumn,region,border_colors):
        region.add((row,collumn))
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == 0 and (neighbour_row,neighbour_collumn) not in region:
                self.explore_empty_region(neighbour_row,neighbour_collumn,region,border_colors)
            elif self.board[neighbour_row][neighbour_collumn] != 0:
                border_colors.add(int(self.board[neighbour_row][neighbour_collumn]))
